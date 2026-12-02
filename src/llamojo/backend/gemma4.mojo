""" Dedicated forward pass graph for Gemma 4 architecture.

Implements:
1. Input token embedding lookup + scaling (sqrt(dim) = sqrt(1536)).
2. Dual-stream Per-Layer Embeddings (PLE) extraction:
   - Token identity lookup from per_layer_token_embd scaled by sqrt(ple_dim) = 16.0
   - Context projection: inputs_embeds @ per_layer_model_proj / sqrt(dim), normalized by per_layer_proj_norm
   - Combined PLE: (proj + tok_embd) / sqrt(2.0)
3. Hybrid transformer layers. Every per-layer shape comes from `LayerWeights.g4_*`, filled from
   the GGUF by `gemma4_apply_layer_plan` (llama.mojo); for gemma-4-E2B that gives:
   - SWA layers: head_dim=256, rope_base=10,000, sliding_window=512
   - Global layers (4, 9, ..., 34): head_dim=512, rope_base=1,000,000, 128 rotated dims, full context
   - Shared KV layers (15..34): read the KV of the last non-shared layer of the same kind (13 / 14)
   - Attention pre-norm, Q/K per-head RMSNorm, unweighted V RMSNorm, RoPE, GQA, output projection, post-attention norm
   - FFN pre-norm, GELU fused gated FFN (per-layer width), down projection, post-FFN norm
   - Per-layer PLE gating: gelu(x @ inp_gate) * ple_slice @ proj -> post_norm -> residual
   - Layer output scalar
4. Final RMSNorm + tied LM-head dot product + logit softcapping (+/- 30.0).
"""

from std.memory import Pointer, unsafe_memcpy, unsafe_memset_zero
from std.math import sqrt
from std.utils import StaticTuple

from ..types import (
    ModelConfig,
    GGMLType,
    ggml_type_size,
    ggml_block_size,
    null_ptr,
)

comptime FloatPtr = Pointer[Float32, MutUntrackedOrigin]
comptime BytePtr = Pointer[UInt8, MutUntrackedOrigin]
from .isa import SIMD_WIDTH, F32xW
from .kernels_norm_rope import (
    rms_norm,
    rms_norm_per_head,
    rms_norm_no_weight,
    apply_rope_neox,
    gelu,
    fused_gelu_mul,
    apply_logit_softcapping,
)
from .kernels_attn import gqa_decode
from .kernels_quant import (
    dot_quant_row,
    dequantize_row,
    gemv_quant,
    gemv_gate_up_fused,
)
from .models import LayerWeights

@always_inline
def is_gemma4_swa_layer(layer: Int) -> Bool:
    """ Default Gemma 4 pattern (4 SWA + 1 global), used only when the GGUF has no
    `gemma4.attention.sliding_window_pattern`."""
    return (layer % 5) != 4


def gemma4_kv_stride(layers: Pointer[LayerWeights, MutUntrackedOrigin], n_layers: Int) -> Int:
    """ Floats per token per layer in the Gemma 4 KV cache: the widest `n_kv_heads * head_dim`."""
    var s = 0
    for l in range(n_layers):
        var lw = layers[unsafe_offset=l]
        s = max(s, lw.g4_n_kv_heads * lw.g4_head_dim)
    return s

def forward_gemma4_single_token(
        token: Int32,
        pos: Int,
        cfg: ModelConfig,
        token_embd: BytePtr,
        token_embd_type: UInt32,
        per_layer_token_embd: BytePtr,
        per_layer_token_embd_type: UInt32,
        per_layer_model_proj: BytePtr,
        per_layer_model_proj_type: UInt32,
        per_layer_proj_norm: FloatPtr,
        layers: Pointer[LayerWeights, MutUntrackedOrigin],
        k_cache: FloatPtr,
        v_cache: FloatPtr,
        max_ctx: Int,
        x: FloatPtr,
        xb: FloatPtr,
        xb2: FloatPtr,
        hb: FloatPtr,
        hb2: FloatPtr,
        q: FloatPtr,
        k_buf: FloatPtr,
        v_buf: FloatPtr,
        att_buf: FloatPtr,
        ple_buf: FloatPtr,
        ple_tok_buf: FloatPtr,
        ple_proj_buf: FloatPtr,
        gate_buf: FloatPtr,
        proj_buf: FloatPtr,
        input_embd: FloatPtr = null_ptr[Float32](),
    ):
    """ Execute pure-Mojo forward pass for a single token or soft multimodal embedding in Gemma 4."""
    var dim = cfg.hidden_dim
    var ple_dim = cfg.ple_dim if cfg.ple_dim > 0 else 256
    var n_layers = cfg.n_layers
    var ple_total = n_layers * ple_dim
    var eps = cfg.norm_eps
    var is_embd_input = Int(input_embd) != 0
    var kv_stride = gemma4_kv_stride(layers, n_layers)

    # ─────────────────────────────────────────────────────────────────────────
    # Step 1: Input Embedding & Scaling (skip sqrt(dim) scaling for raw embd)
    # ─────────────────────────────────────────────────────────────────────────
    if is_embd_input:
        unsafe_memcpy(dest=x, src=input_embd, count=dim)
    else:
        var blk_sz_emb = Int(ggml_block_size(token_embd_type))
        var type_sz_emb = Int(ggml_type_size(token_embd_type))
        var bpr_emb = (dim // blk_sz_emb) * type_sz_emb
        var row_ptr = token_embd.unsafe_offset(Int(token) * bpr_emb)
        dequantize_row(token_embd_type, row_ptr, x, dim)

        var embd_scale = sqrt(Float32(dim))
        for i in range(dim):
            x[unsafe_offset=i] *= embd_scale

    # ─────────────────────────────────────────────────────────────────────────
    # Step 2: Dual-Stream Per-Layer Embeddings (PLE)
    # ─────────────────────────────────────────────────────────────────────────
    if Int(per_layer_token_embd) != 0 and Int(per_layer_model_proj) != 0:
        # 2a. Token identity lookup: multimodal embedding path uses pad_token_id = 0
        #     matching llama.cpp src/models/gemma4.cpp:493-504
        var ple_token = 0 if is_embd_input else Int(token)
        var blk_sz_ple = Int(ggml_block_size(per_layer_token_embd_type))
        var type_sz_ple = Int(ggml_type_size(per_layer_token_embd_type))
        var bpr_ple = (ple_total // blk_sz_ple) * type_sz_ple
        var ple_row_ptr = per_layer_token_embd.unsafe_offset(ple_token * bpr_ple)
        dequantize_row(per_layer_token_embd_type, ple_row_ptr, ple_tok_buf, ple_total)

        var tok_embd_scale = sqrt(Float32(ple_dim)) # sqrt(256) = 16.0
        for i in range(ple_total):
            ple_tok_buf[unsafe_offset=i] *= tok_embd_scale

        # 2b. Context projection: x @ per_layer_model_proj (dim -> ple_total)
        gemv_quant(ple_proj_buf, per_layer_model_proj, per_layer_model_proj_type, x, ple_total, dim)

        var proj_scale = Float32(1.0) / sqrt(Float32(dim))
        for i in range(ple_total):
            ple_proj_buf[unsafe_offset=i] *= proj_scale

        # Normalize each layer's slice with per_layer_proj_norm
        for l in range(n_layers):
            var slice_ptr = ple_proj_buf.unsafe_offset(l * ple_dim)
            rms_norm(slice_ptr, slice_ptr, per_layer_proj_norm, ple_dim, eps)

        # 2c. Stream fusion: (proj + tok_embd) / sqrt(2.0)
        var fusion_scale = Float32(1.0) / sqrt(Float32(2.0))
        for i in range(ple_total):
            ple_buf[unsafe_offset=i] = (ple_proj_buf[unsafe_offset=i] + ple_tok_buf[unsafe_offset=i]) * fusion_scale

    # ─────────────────────────────────────────────────────────────────────────
    # Step 3: Transformer layers (shapes from the per-layer GGUF plan)
    # ─────────────────────────────────────────────────────────────────────────
    for l in range(n_layers):
        var lw = layers[unsafe_offset=l]
        var is_swa = lw.g4_is_swa
        var head_dim = lw.g4_head_dim
        var n_heads = lw.g4_n_heads
        var n_kv_heads = lw.g4_n_kv_heads
        var q_dim = n_heads * head_dim
        var kv_dim = n_kv_heads * head_dim
        var rope_theta = lw.g4_rope_theta

        # --- A. Pre-Attention RMSNorm ---
        rms_norm(xb, x, lw.attn_norm, dim, eps)

        # --- B. Query Projection ---
        gemv_quant(q, lw.wq, lw.dtype_q, xb, q_dim, dim)

        # Q per-head RMSNorm
        if Int(lw.attn_q_norm) != 0:
            rms_norm_per_head(q, lw.attn_q_norm, n_heads, head_dim, eps)

        # Q RoPE (proportional RoPE: dims past g4_n_rot have rope_freqs = inf and stay unrotated)
        var max_rot = lw.g4_n_rot
        apply_rope_neox(q, k_buf, n_heads, 0, head_dim, pos, rope_theta, Float32(1.0), max_rot)

        # --- C. Key / Value Projection & Cache ---
        var phys_layer = lw.g4_kv_layer
        if phys_layer == l:
            # Active KV layer: compute K & V
            var blk_sz_k = Int(ggml_block_size(lw.dtype_k))
            var type_sz_k = Int(ggml_type_size(lw.dtype_k))
            var bpr_k = (dim // blk_sz_k) * type_sz_k
            for r in range(kv_dim):
                var w_row = lw.wk.unsafe_offset(r * bpr_k)
                k_buf[unsafe_offset=r] = dot_quant_row(lw.dtype_k, w_row, xb, dim)

            var blk_sz_v = Int(ggml_block_size(lw.dtype_v))
            var type_sz_v = Int(ggml_type_size(lw.dtype_v))
            var bpr_v = (dim // blk_sz_v) * type_sz_v
            for r in range(kv_dim):
                var w_row = lw.wv.unsafe_offset(r * bpr_v)
                v_buf[unsafe_offset=r] = dot_quant_row(lw.dtype_v, w_row, xb, dim)

            # K per-head RMSNorm
            if Int(lw.attn_k_norm) != 0:
                rms_norm_per_head(k_buf, lw.attn_k_norm, n_kv_heads, head_dim, eps)

            # V unweighted RMSNorm, per KV head
            for h in range(n_kv_heads):
                var v_head = v_buf.unsafe_offset(h * head_dim)
                rms_norm_no_weight(v_head, v_head, head_dim, eps)

            # K RoPE
            apply_rope_neox(q, k_buf, 0, n_kv_heads, head_dim, pos, rope_theta, Float32(1.0), max_rot)

            # Store to KV cache at slot pos
            var cache_k = k_cache.unsafe_offset((l * max_ctx + pos) * kv_stride)
            var cache_v = v_cache.unsafe_offset((l * max_ctx + pos) * kv_stride)
            unsafe_memcpy(dest=cache_k, src=k_buf, count=kv_dim)
            unsafe_memcpy(dest=cache_v, src=v_buf, count=kv_dim)

        # --- D. Attention Computation ---
        var layer_k_cache_base = k_cache.unsafe_offset(phys_layer * max_ctx * kv_stride)
        var layer_v_cache_base = v_cache.unsafe_offset(phys_layer * max_ctx * kv_stride)
        var sw_len = cfg.sliding_window if is_swa else 0
        gqa_decode(
            q,
            layer_k_cache_base,
            layer_v_cache_base,
            att_buf,
            xb2,
            pos,
            n_heads,
            n_kv_heads,
            head_dim,
            max_ctx,
            0,
            n_heads,
            sliding_window=sw_len,
            attn_scale=Float32(1.0), # Gemma 4 uses 1.0 attention scale
            stride_kv=kv_stride,     # cache rows are padded to the widest layer
        )

        # --- E. Attention Output Projection + Post-Attention Norm + Residual ---
        gemv_quant(xb, lw.wo, lw.dtype_o, xb2, dim, q_dim)

        if Int(lw.post_attention_norm) != 0:
            rms_norm(xb, xb, lw.post_attention_norm, dim, eps)

        for i in range(dim):
            x[unsafe_offset=i] += xb[unsafe_offset=i]

        # --- F. Feed-Forward Network (GELU Gated) ---
        var hidden_dim = lw.g4_ffn_dim
        rms_norm(xb, x, lw.ffn_norm, dim, eps)

        gemv_gate_up_fused(hb, lw.w_gate, lw.dtype_gate, lw.w_up, lw.dtype_up, xb, hidden_dim, dim)

        gemv_quant(xb, lw.w_down, lw.dtype_down, hb, dim, hidden_dim)

        if Int(lw.post_ffw_norm) != 0:
            rms_norm(xb, xb, lw.post_ffw_norm, dim, eps)

        for i in range(dim):
            x[unsafe_offset=i] += xb[unsafe_offset=i]

        # --- G. Per-Layer Embedding Residual Injection ---
        if Int(lw.inp_gate) != 0 and Int(lw.proj) != 0:
            # 1. Gate: gelu(x @ inp_gate)
            var blk_sz_ig = Int(ggml_block_size(lw.dtype_inp_gate))
            var type_sz_ig = Int(ggml_type_size(lw.dtype_inp_gate))
            var bpr_ig = (dim // blk_sz_ig) * type_sz_ig
            for r in range(ple_dim):
                var w_row = lw.inp_gate.unsafe_offset(r * bpr_ig)
                gate_buf[unsafe_offset=r] = dot_quant_row(lw.dtype_inp_gate, w_row, x, dim)

            for i in range(ple_dim):
                gate_buf[unsafe_offset=i] = gelu(gate_buf[unsafe_offset=i])

            # 2. Modulate: gate * ple_slice
            var ple_slice = ple_buf.unsafe_offset(l * ple_dim)
            for i in range(ple_dim):
                gate_buf[unsafe_offset=i] *= ple_slice[unsafe_offset=i]

            # 3. Projection: modulated @ proj (ple_dim -> dim)
            var blk_sz_pr = Int(ggml_block_size(lw.dtype_proj))
            var type_sz_pr = Int(ggml_type_size(lw.dtype_proj))
            var bpr_pr = (ple_dim // blk_sz_pr) * type_sz_pr
            for r in range(dim):
                var w_row = lw.proj.unsafe_offset(r * bpr_pr)
                proj_buf[unsafe_offset=r] = dot_quant_row(lw.dtype_proj, w_row, gate_buf, ple_dim)

            # 4. Post-norm + residual
            if Int(lw.post_norm) != 0:
                rms_norm(proj_buf, proj_buf, lw.post_norm, dim, eps)

            for i in range(dim):
                x[unsafe_offset=i] += proj_buf[unsafe_offset=i]

        # --- H. Layer Output Scalar ---
        if lw.layer_output_scale != 1.0:
            for i in range(dim):
                x[unsafe_offset=i] *= lw.layer_output_scale


def forward_gemma4_single_embd(
        embd: FloatPtr,
        pos: Int,
        cfg: ModelConfig,
        token_embd: BytePtr,
        token_embd_type: UInt32,
        per_layer_token_embd: BytePtr,
        per_layer_token_embd_type: UInt32,
        per_layer_model_proj: BytePtr,
        per_layer_model_proj_type: UInt32,
        per_layer_proj_norm: FloatPtr,
        layers: Pointer[LayerWeights, MutUntrackedOrigin],
        k_cache: FloatPtr,
        v_cache: FloatPtr,
        max_ctx: Int,
        x: FloatPtr,
        xb: FloatPtr,
        xb2: FloatPtr,
        hb: FloatPtr,
        hb2: FloatPtr,
        q: FloatPtr,
        k_buf: FloatPtr,
        v_buf: FloatPtr,
        att_buf: FloatPtr,
        ple_buf: FloatPtr,
        ple_tok_buf: FloatPtr,
        ple_proj_buf: FloatPtr,
        gate_buf: FloatPtr,
        proj_buf: FloatPtr,
    ):
    """ Execute pure-Mojo Gemma 4 forward pass for a pre-projected soft multimodal embedding `embd[dim]`."""
    forward_gemma4_single_token(
        Int32(0),
        pos,
        cfg,
        token_embd,
        token_embd_type,
        per_layer_token_embd,
        per_layer_token_embd_type,
        per_layer_model_proj,
        per_layer_model_proj_type,
        per_layer_proj_norm,
        layers,
        k_cache,
        v_cache,
        max_ctx,
        x,
        xb,
        xb2,
        hb,
        hb2,
        q,
        k_buf,
        v_buf,
        att_buf,
        ple_buf,
        ple_tok_buf,
        ple_proj_buf,
        gate_buf,
        proj_buf,
        input_embd=embd,
    )

""" Batched prefill and multi-sequence decoding for dense decoders (Llama, Mistral, Ministral, Gemma 3, Gemma 4).

Runs up to `n_tok` tokens through all layers together, so every weight matrix is read once per
batch rather than once per token (matrix-matrix instead of matrix-vector). Same math and same KV
cache layout as `forward_layer_dense`. The tokens may belong to different sequences when the KV
slots are passed explicitly (one GRPO rollout step = one batch with the next token of every sequence).

Gemma 3 (`cfg.arch == "gemma3"`) runs through the same loop with its own steps:
- per-head RMSNorm of Q and K before RoPE;
- NeoX RoPE with the layer's base (`g4_rope_theta`: 1e4 on sliding layers, 1e6 on global ones);
- query scale `cfg.query_scale`;
- a sliding window on the sliding layers only;
- RMSNorm of the attention and FFN outputs (`post_attention_norm`, `post_ffw_norm`) before each residual add;
- a tanh-GELU gate in place of SiLU.

Gemma 4 (`cfg.arch == "gemma4"`) does the same, and in addition:
- every layer has its own number of heads, head size and FFN width (`LayerWeights.g4_*`); rows of the KV cache
  are padded to the widest layer;
- shared-KV layers project only Q and read the cache of layer `g4_kv_layer`;
- V is RMS-normalized without weights, global layers rotate only `g4_n_rot` dims, and the query scale is 1;
- after the FFN, the per-layer embeddings (`gemma4_ple_batch`) are gated and added, then the output is scaled.

The embedding scale is applied when the embeddings are loaded (`llama.mojo`). GGUF norm weights already
hold Gemma's `1 + w`.
"""

from std.memory import Pointer, unsafe_memcpy, unsafe_memset_zero
from std.memory.alloc import unsafe_alloc
from std.math import sqrt
from max.algorithm import parallelize

from ..types import ModelConfig, ggml_block_size, ggml_type_size, null_ptr
from .threadpool import LlamaPoolSharedPtr, llama_barrier, chunk_start, chunk_end
from .kernels_norm_rope import (
    rms_norm, rms_norm_no_weight, fused_silu_mul, fused_gelu_mul, rms_norm_per_head, apply_rope_neox,
)
from .kernels_quant import BytePtr, FloatPtr, dequantize_row, quantize_row_q8_k
from .kernels_gemm_quant import gemm_quant_rows
from .kernels_attn import gqa_decode_head, gqa_decode_head_slots
from .gemma4 import gemma4_kv_stride
from .models import LayerWeights, apply_dense_rope, dense_attn_scale

comptime DENSE_UBATCH = 32


def dense_batch_supported(layers: Pointer[LayerWeights, MutUntrackedOrigin], n_layers: Int, gemma4: Bool = False) -> Bool:
    """ True when every layer is a complete dense (non-MoE) decoder layer.

    In Gemma 4, shared-KV layers have no K and V projections, and the per-layer embedding part is optional
    (the larger models do not have it).
    """
    for l in range(n_layers):
        ref lw = layers[unsafe_offset=l]
        if lw.is_moe:
            return False
        if Int(lw.attn_norm) == 0 or Int(lw.ffn_norm) == 0:
            return False
        if Int(lw.wq) == 0 or Int(lw.wo) == 0:
            return False
        var own_kv = not gemma4 or lw.g4_kv_layer == l
        if own_kv and (Int(lw.wk) == 0 or Int(lw.wv) == 0):
            return False
        if Int(lw.w_gate) == 0 or Int(lw.w_up) == 0 or Int(lw.w_down) == 0:
            return False
        if gemma4:
            if Int(lw.attn_q_norm) == 0 or (own_kv and Int(lw.attn_k_norm) == 0):
                return False
            if Int(lw.post_attention_norm) == 0 or Int(lw.post_ffw_norm) == 0:
                return False
            if (Int(lw.inp_gate) == 0) != (Int(lw.proj) == 0) or (Int(lw.inp_gate) == 0) != (Int(lw.post_norm) == 0):
                return False
    return True


def gemma4_ple_batch(
    cfg: ModelConfig,
    first_layer: Int,
    end_layer: Int,
    n_tok: Int,
    tokens: Pointer[Int32, MutUntrackedOrigin],
    embd: FloatPtr,
    token_table: BytePtr,
    token_table_type: UInt32,
    model_proj: BytePtr,
    model_proj_type: UInt32,
    proj_norm: FloatPtr,
    ple: FloatPtr,
    workers: Int,
):
    """ Per-layer embeddings of layers [first_layer, end_layer): ple[n_tok, n_layers, ple_dim].

    Each is (rms_norm(embd @ model_proj / sqrt(dim)) + table[token] * sqrt(ple_dim)) / sqrt(2). `embd[n_tok, dim]`
    holds the scaled input embeddings. With `tokens` null (multimodal embeddings), token 0 is looked up.
    """
    var dim = cfg.hidden_dim
    var ple_dim = cfg.ple_dim
    var total = cfg.n_layers * ple_dim
    var r0 = first_layer * ple_dim
    var n_rows = (end_layer - first_layer) * ple_dim
    var q8_stride = (dim // 256 + 1) * 292
    var q8 = unsafe_alloc[UInt8](n_tok * q8_stride)
    if dim % 256 == 0:
        for t in range(n_tok):
            quantize_row_q8_k(embd.unsafe_offset(t * dim), q8.unsafe_offset(t * q8_stride), dim)

    def project(wid: Int) {imm}:
        gemm_quant_rows(model_proj_type, model_proj, r0 + chunk_start(n_rows, wid, workers),
                        r0 + chunk_end(n_rows, wid, workers), dim, embd, dim, q8, q8_stride, n_tok, ple, total)

    var bytes_per_row = total // Int(ggml_block_size(token_table_type)) * Int(ggml_type_size(token_table_type))
    var proj_scale = Float32(1.0) / sqrt(Float32(dim))
    var token_scale = sqrt(Float32(ple_dim))
    var half = Float32(1.0) / sqrt(Float32(2.0))

    def fuse(wid: Int) {imm}:
        var by_token = unsafe_alloc[Float32](total)
        for t in range(chunk_start(n_tok, wid, workers), chunk_end(n_tok, wid, workers)):
            var id = Int(tokens[unsafe_offset=t]) if Int(tokens) != 0 else 0
            dequantize_row(token_table_type, token_table.unsafe_offset(id * bytes_per_row), by_token, total)
            var out = ple.unsafe_offset(t * total)
            for i in range(r0, r0 + n_rows):
                out[unsafe_offset=i] *= proj_scale
            for l in range(first_layer, end_layer):
                var part = out.unsafe_offset(l * ple_dim)
                rms_norm(part, part, proj_norm, ple_dim, cfg.norm_eps)
            for i in range(r0, r0 + n_rows):
                out[unsafe_offset=i] = (out[unsafe_offset=i] + by_token[unsafe_offset=i] * token_scale) * half
        by_token.unsafe_free()

    if workers == 1:
        project(0)
        fuse(0)
    else:
        parallelize(project, workers, workers)
        parallelize(fuse, workers, workers)
    q8.unsafe_free()


def _add_normed_rows(x: FloatPtr, src: FloatPtr, w: FloatPtr, dim: Int, eps: Float32, t0: Int, t1: Int):
    """ x[t] += rms_norm(src[t]) * w for rows t in [t0, t1); `src` is normalized in place (Gemma post-norm)."""
    for t in range(t0, t1):
        var s_row = src.unsafe_offset(t * dim)
        rms_norm(s_row, s_row, w, dim, eps)
        var x_row = x.unsafe_offset(t * dim)
        for i in range(dim):
            x_row[unsafe_offset=i] += s_row[unsafe_offset=i]


def forward_dense_batch(
    layers: Pointer[LayerWeights, MutUntrackedOrigin],
    cfg: ModelConfig,
    n_tok: Int,
    positions: Pointer[Int32, MutUntrackedOrigin],
    x: FloatPtr,
    k_cache: FloatPtr,
    v_cache: FloatPtr,
    max_ctx: Int,
    sh: LlamaPoolSharedPtr,
    kv_slots: Pointer[Int32, MutUntrackedOrigin] = null_ptr[Int32](),
    attn_slots: Pointer[Int32, MutUntrackedOrigin] = null_ptr[Int32](),
    n_attn_slots: Pointer[Int32, MutUntrackedOrigin] = null_ptr[Int32](),
    attn_slots_swa: Pointer[Int32, MutUntrackedOrigin] = null_ptr[Int32](),
    n_attn_slots_swa: Pointer[Int32, MutUntrackedOrigin] = null_ptr[Int32](),
    ple: FloatPtr = null_ptr[Float32](),
    first_layer: Int = 0,
    end_layer: Int = -1,
    tap_index: Pointer[Int32, MutUntrackedOrigin] = null_ptr[Int32](),
    taps: FloatPtr = null_ptr[Float32](),
    tap_stride: Int = 0,
):
    """ x[n_tok, hidden_dim] holds token embeddings on entry and final hidden states on return.

    `first_layer` and `end_layer` (-1: all) select the layers to run; from a later layer on, `x` holds the output
    of layer `first_layer - 1`, and the KV cache the keys and values of the layers before it. With `tap_index`,
    the output of layer `l` is also copied to `taps + tap_index[l] * tap_stride`, unless that index is negative.
    `ple[n_tok, n_layers, ple_dim]` is needed by Gemma 4 models with per-layer embeddings.

    By default the KV cache is indexed by position. With `kv_slots`, token `t` writes its K/V to slot
    `kv_slots[t]` and attends the `n_attn_slots[t]` slots listed from `attn_slots[t * max_ctx]`
    (sliding window already applied). Slots must be distinct within the batch.

    Gemma 3 and 4 have sliding and global layers. With slots, `attn_slots` is the global list (no window)
    and `attn_slots_swa` / `n_attn_slots_swa` the sliding-window list used by the sliding layers.
    """
    var by_slot = Int(kv_slots) != 0
    var g4 = cfg.arch == "gemma4"
    var gemma = g4 or cfg.arch == "gemma3"
    var last = end_layer if end_layer >= 0 else cfg.n_layers
    var workers = sh[].workers
    var dim = cfg.hidden_dim
    var ff = cfg.intermediate_dim
    var q_dim = cfg.n_heads * cfg.head_dim
    var kv_stride = cfg.n_kv_heads * cfg.head_dim  # floats per token in one layer of the KV cache
    var ple_dim = cfg.ple_dim if Int(ple) != 0 else 0
    if g4:  # the widest layer
        kv_stride = gemma4_kv_stride(layers, cfg.n_layers)
        for l in range(cfg.n_layers):
            ref lw = layers[unsafe_offset=l]
            q_dim = max(q_dim, lw.g4_n_heads * lw.g4_head_dim)
            ff = max(ff, lw.g4_ffn_dim)
    var q8_stride = (max(max(dim, ple_dim), max(q_dim, ff)) // 256 + 1) * 292

    var normed = unsafe_alloc[Float32](n_tok * dim)
    var q = unsafe_alloc[Float32](n_tok * q_dim)
    var k = unsafe_alloc[Float32](n_tok * kv_stride)
    var v = unsafe_alloc[Float32](n_tok * kv_stride)
    var att_out = unsafe_alloc[Float32](n_tok * q_dim)
    var gate = unsafe_alloc[Float32](n_tok * ff)
    var up = unsafe_alloc[Float32](n_tok * ff)
    var q8 = unsafe_alloc[UInt8](n_tok * q8_stride)
    var scores = unsafe_alloc[Float32](workers * max_ctx)
    var proj = unsafe_alloc[Float32](n_tok * dim) if gemma else null_ptr[Float32]()  # o / down output before its norm
    var ple_gate = unsafe_alloc[Float32](n_tok * max(ple_dim, 1))
    unsafe_memset_zero(q8, n_tok * q8_stride)

    def worker_fn(wid: Int) {imm}:
        var t0 = chunk_start(n_tok, wid, workers)
        var t1 = chunk_end(n_tok, wid, workers)

        for l in range(first_layer, last):
            var lw = layers[unsafe_offset=l].copy()
            var n_heads = lw.g4_n_heads if g4 else cfg.n_heads
            var n_kv_heads = lw.g4_n_kv_heads if g4 else cfg.n_kv_heads
            var head_dim = lw.g4_head_dim if g4 else cfg.head_dim
            var ff = lw.g4_ffn_dim if g4 else cfg.intermediate_dim
            var q_dim = n_heads * head_dim
            var kv_dim = n_kv_heads * head_dim
            var kv_layer = lw.g4_kv_layer if g4 else l
            var own_kv = kv_layer == l
            var cache_k = k_cache.unsafe_offset(kv_layer * max_ctx * kv_stride)
            var cache_v = v_cache.unsafe_offset(kv_layer * max_ctx * kv_stride)

            # 1. Attention RMSNorm + activation quantization, split over tokens
            for t in range(t0, t1):
                var row = normed.unsafe_offset(t * dim)
                rms_norm(row, x.unsafe_offset(t * dim), lw.attn_norm, dim, cfg.norm_eps)
                if dim % 256 == 0:
                    quantize_row_q8_k(row, q8.unsafe_offset(t * q8_stride), dim)
            llama_barrier(sh)

            # 2. QKV projections, split over weight rows
            gemm_quant_rows(lw.dtype_q, lw.wq, chunk_start(q_dim, wid, workers), chunk_end(q_dim, wid, workers),
                            dim, normed, dim, q8, q8_stride, n_tok, q, q_dim)
            var kv0 = chunk_start(kv_dim, wid, workers)
            var kv1 = chunk_end(kv_dim, wid, workers)
            if own_kv:
                gemm_quant_rows(lw.dtype_k, lw.wk, kv0, kv1, dim, normed, dim, q8, q8_stride, n_tok, k, kv_dim)
                gemm_quant_rows(lw.dtype_v, lw.wv, kv0, kv1, dim, normed, dim, q8, q8_stride, n_tok, v, kv_dim)
            llama_barrier(sh)

            # 3. RoPE and KV-cache writes, split over tokens
            for t in range(t0, t1):
                var pos = Int(positions[unsafe_offset=t])
                var k_row = k.unsafe_offset(t * kv_dim)
                var v_row = v.unsafe_offset(t * kv_dim)
                if gemma:
                    var q_row = q.unsafe_offset(t * q_dim)
                    rms_norm_per_head(q_row, lw.attn_q_norm, n_heads, head_dim, cfg.norm_eps)
                    if own_kv:
                        rms_norm_per_head(k_row, lw.attn_k_norm, n_kv_heads, head_dim, cfg.norm_eps)
                        if g4:
                            for h in range(n_kv_heads):
                                var v_head = v_row.unsafe_offset(h * head_dim)
                                rms_norm_no_weight(v_head, v_head, head_dim, cfg.norm_eps)
                    apply_rope_neox(q_row, k_row, n_heads, n_kv_heads if own_kv else 0, head_dim, pos,
                                    lw.g4_rope_theta, 1.0, lw.g4_n_rot if g4 else -1)
                else:
                    apply_dense_rope(cfg, q.unsafe_offset(t * q_dim), k_row, pos)
                if own_kv:
                    var slot = Int(kv_slots[unsafe_offset=t]) if by_slot else pos
                    unsafe_memcpy(dest=cache_k.unsafe_offset(slot * kv_stride), src=k_row, count=kv_dim)
                    unsafe_memcpy(dest=cache_v.unsafe_offset(slot * kv_stride), src=v_row, count=kv_dim)
            llama_barrier(sh)  # every key of the batch is cached before any query attends

            # 4. Causal attention, (token, head) pairs interleaved over workers
            var window = cfg.sliding_window
            var slots = attn_slots
            var n_slots = n_attn_slots
            if gemma:
                window = cfg.sliding_window if lw.g4_is_swa else 0
                if lw.g4_is_swa and Int(attn_slots_swa) != 0:
                    slots = attn_slots_swa
                    n_slots = n_attn_slots_swa
            var task = wid
            while task < n_tok * n_heads:
                var t = task // n_heads
                var h = task % n_heads
                var pos = Int(positions[unsafe_offset=t])
                var scale = Float32(1.0) if g4 else (cfg.query_scale if gemma else dense_attn_scale(cfg, pos))
                if by_slot:
                    gqa_decode_head_slots(
                        q.unsafe_offset(t * q_dim), cache_k, cache_v, scores.unsafe_offset(wid * max_ctx),
                        att_out.unsafe_offset(t * q_dim + h * head_dim), h,
                        slots.unsafe_offset(t * max_ctx), Int(n_slots[unsafe_offset=t]),
                        n_heads, n_kv_heads, head_dim, attn_scale=scale, stride_kv=kv_stride,
                    )
                else:
                    gqa_decode_head(
                        q.unsafe_offset(t * q_dim), cache_k, cache_v, scores.unsafe_offset(wid * max_ctx),
                        att_out.unsafe_offset(t * q_dim + h * head_dim), h, pos,
                        n_heads, n_kv_heads, head_dim, max_ctx,
                        sliding_window=window, attn_scale=scale, stride_kv=kv_stride,
                    )
                task += workers
            llama_barrier(sh)

            # 5. Output projection + residual
            for t in range(t0, t1):
                if q_dim % 256 == 0:
                    quantize_row_q8_k(att_out.unsafe_offset(t * q_dim), q8.unsafe_offset(t * q8_stride), q_dim)
            llama_barrier(sh)
            var d0 = chunk_start(dim, wid, workers)
            var d1 = chunk_end(dim, wid, workers)
            if gemma:
                gemm_quant_rows(lw.dtype_o, lw.wo, d0, d1, q_dim, att_out, q_dim, q8, q8_stride, n_tok, proj, dim)
                llama_barrier(sh)
                _add_normed_rows(x, proj, lw.post_attention_norm, dim, cfg.norm_eps, t0, t1)
            else:
                gemm_quant_rows(lw.dtype_o, lw.wo, d0, d1, q_dim, att_out, q_dim, q8, q8_stride, n_tok, x, dim, add=True)
            llama_barrier(sh)

            # 6. FFN RMSNorm + gate / up projections
            for t in range(t0, t1):
                var row = normed.unsafe_offset(t * dim)
                rms_norm(row, x.unsafe_offset(t * dim), lw.ffn_norm, dim, cfg.norm_eps)
                if dim % 256 == 0:
                    quantize_row_q8_k(row, q8.unsafe_offset(t * q8_stride), dim)
            llama_barrier(sh)
            var f0 = chunk_start(ff, wid, workers)
            var f1 = chunk_end(ff, wid, workers)
            gemm_quant_rows(lw.dtype_gate, lw.w_gate, f0, f1, dim, normed, dim, q8, q8_stride, n_tok, gate, ff)
            gemm_quant_rows(lw.dtype_up, lw.w_up, f0, f1, dim, normed, dim, q8, q8_stride, n_tok, up, ff)
            llama_barrier(sh)

            # 7. SwiGLU, then down projection + residual
            for t in range(t0, t1):
                var g_row = gate.unsafe_offset(t * ff)
                if gemma:
                    fused_gelu_mul(g_row, up.unsafe_offset(t * ff), g_row, ff)
                else:
                    fused_silu_mul(g_row, up.unsafe_offset(t * ff), g_row, ff)
                if ff % 256 == 0:
                    quantize_row_q8_k(g_row, q8.unsafe_offset(t * q8_stride), ff)
            llama_barrier(sh)
            if gemma:
                gemm_quant_rows(lw.dtype_down, lw.w_down, d0, d1, ff, gate, ff, q8, q8_stride, n_tok, proj, dim)
                llama_barrier(sh)
                _add_normed_rows(x, proj, lw.post_ffw_norm, dim, cfg.norm_eps, t0, t1)
            else:
                gemm_quant_rows(lw.dtype_down, lw.w_down, d0, d1, ff, gate, ff, q8, q8_stride, n_tok, x, dim, add=True)
            llama_barrier(sh)

            # 8. Gemma 4: per-layer embeddings, then the output scale
            if ple_dim > 0 and Int(lw.inp_gate) != 0:
                for t in range(t0, t1):
                    if dim % 256 == 0:
                        quantize_row_q8_k(x.unsafe_offset(t * dim), q8.unsafe_offset(t * q8_stride), dim)
                llama_barrier(sh)
                gemm_quant_rows(lw.dtype_inp_gate, lw.inp_gate, chunk_start(ple_dim, wid, workers),
                                chunk_end(ple_dim, wid, workers), dim, x, dim, q8, q8_stride, n_tok, ple_gate, ple_dim)
                llama_barrier(sh)
                for t in range(t0, t1):
                    var g_row = ple_gate.unsafe_offset(t * ple_dim)
                    fused_gelu_mul(g_row, ple.unsafe_offset((t * cfg.n_layers + l) * ple_dim), g_row, ple_dim)
                    if ple_dim % 256 == 0:
                        quantize_row_q8_k(g_row, q8.unsafe_offset(t * q8_stride), ple_dim)
                llama_barrier(sh)
                gemm_quant_rows(lw.dtype_proj, lw.proj, d0, d1, ple_dim, ple_gate, ple_dim, q8, q8_stride, n_tok, proj, dim)
                llama_barrier(sh)
                _add_normed_rows(x, proj, lw.post_norm, dim, cfg.norm_eps, t0, t1)
            if g4 and lw.layer_output_scale != 1.0:
                for i in range(t0 * dim, t1 * dim):
                    x[unsafe_offset=i] *= lw.layer_output_scale
            if Int(tap_index) != 0 and tap_index[unsafe_offset=l] >= 0:
                var tap = taps.unsafe_offset(Int(tap_index[unsafe_offset=l]) * tap_stride)
                unsafe_memcpy(dest=tap.unsafe_offset(t0 * dim), src=x.unsafe_offset(t0 * dim), count=(t1 - t0) * dim)
            llama_barrier(sh)

    if workers == 1:
        worker_fn(0)
    else:
        parallelize(worker_fn, workers, workers)

    normed.unsafe_free()
    q.unsafe_free()
    k.unsafe_free()
    v.unsafe_free()
    att_out.unsafe_free()
    gate.unsafe_free()
    up.unsafe_free()
    q8.unsafe_free()
    scores.unsafe_free()
    ple_gate.unsafe_free()
    if gemma:
        proj.unsafe_free()


def lm_head_batch(
    dtype: UInt32,
    w: BytePtr,
    vocab_size: Int,
    dim: Int,
    output_norm: FloatPtr,
    norm_eps: Float32,
    hidden: FloatPtr,
    n_tok: Int,
    logits: FloatPtr,
    workers: Int,
):
    """ logits[t, vocab_size] = w @ rms_norm(hidden[t, dim]) for `n_tok` consecutive tokens."""
    var q8_stride = (dim // 256 + 1) * 292
    var normed = unsafe_alloc[Float32](n_tok * dim)
    var q8 = unsafe_alloc[UInt8](n_tok * q8_stride)
    for t in range(n_tok):
        var row = normed.unsafe_offset(t * dim)
        rms_norm(row, hidden.unsafe_offset(t * dim), output_norm, dim, norm_eps)
        if dim % 256 == 0:
            quantize_row_q8_k(row, q8.unsafe_offset(t * q8_stride), dim)

    def worker_fn(wid: Int) {imm}:
        gemm_quant_rows(dtype, w, chunk_start(vocab_size, wid, workers), chunk_end(vocab_size, wid, workers),
                        dim, normed, dim, q8, q8_stride, n_tok, logits, vocab_size)

    if workers == 1:
        worker_fn(0)
    else:
        parallelize(worker_fn, workers, workers)
    normed.unsafe_free()
    q8.unsafe_free()

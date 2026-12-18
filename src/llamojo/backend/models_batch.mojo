""" Batched prefill and multi-sequence decoding for dense decoders (Llama, Mistral, Ministral, Gemma 3).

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

The embedding scale is applied when the embeddings are loaded (`llama.mojo`). GGUF norm weights already
hold Gemma's `1 + w`.
"""

from std.memory import Pointer, unsafe_memcpy, unsafe_memset_zero
from std.memory.alloc import unsafe_alloc
from max.algorithm import parallelize

from ..types import ModelConfig, null_ptr
from .threadpool import LlamaPoolSharedPtr, llama_barrier, chunk_start, chunk_end
from .kernels_norm_rope import rms_norm, fused_silu_mul, fused_gelu_mul, rms_norm_per_head, apply_rope_neox
from .kernels_quant import BytePtr, FloatPtr, quantize_row_q8_k
from .kernels_gemm_quant import gemm_quant_rows
from .kernels_attn import gqa_decode_head, gqa_decode_head_slots
from .models import LayerWeights, apply_dense_rope, dense_attn_scale

comptime DENSE_UBATCH = 32


def dense_batch_supported(layers: Pointer[LayerWeights, MutUntrackedOrigin], n_layers: Int) -> Bool:
    """ True when every layer is a complete dense (non-MoE) decoder layer."""
    for l in range(n_layers):
        ref lw = layers[unsafe_offset=l]
        if lw.is_moe:
            return False
        if Int(lw.attn_norm) == 0 or Int(lw.ffn_norm) == 0:
            return False
        if Int(lw.wq) == 0 or Int(lw.wk) == 0 or Int(lw.wv) == 0 or Int(lw.wo) == 0:
            return False
        if Int(lw.w_gate) == 0 or Int(lw.w_up) == 0 or Int(lw.w_down) == 0:
            return False
    return True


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
):
    """ x[n_tok, hidden_dim] holds token embeddings on entry and final hidden states on return.

    By default the KV cache is indexed by position. With `kv_slots`, token `t` writes its K/V to slot
    `kv_slots[t]` and attends the `n_attn_slots[t]` slots listed from `attn_slots[t * max_ctx]`
    (sliding window already applied). Slots must be distinct within the batch.

    Gemma 3 has sliding and global layers. With slots, `attn_slots` is the global list (no window)
    and `attn_slots_swa` / `n_attn_slots_swa` the sliding-window list used by the sliding layers.
    """
    var by_slot = Int(kv_slots) != 0
    var g3 = cfg.arch == "gemma3"
    var workers = sh[].workers
    var dim = cfg.hidden_dim
    var ff = cfg.intermediate_dim
    var q_dim = cfg.n_heads * cfg.head_dim
    var kv_dim = cfg.n_kv_heads * cfg.head_dim
    var q8_stride = (max(dim, max(q_dim, ff)) // 256 + 1) * 292

    var normed = unsafe_alloc[Float32](n_tok * dim)
    var q = unsafe_alloc[Float32](n_tok * q_dim)
    var k = unsafe_alloc[Float32](n_tok * kv_dim)
    var v = unsafe_alloc[Float32](n_tok * kv_dim)
    var att_out = unsafe_alloc[Float32](n_tok * q_dim)
    var gate = unsafe_alloc[Float32](n_tok * ff)
    var up = unsafe_alloc[Float32](n_tok * ff)
    var q8 = unsafe_alloc[UInt8](n_tok * q8_stride)
    var scores = unsafe_alloc[Float32](workers * max_ctx)
    var proj = unsafe_alloc[Float32](n_tok * dim) if g3 else null_ptr[Float32]()  # o / down output before its norm
    unsafe_memset_zero(q8, n_tok * q8_stride)

    def worker_fn(wid: Int) {imm}:
        var t0 = chunk_start(n_tok, wid, workers)
        var t1 = chunk_end(n_tok, wid, workers)

        for l in range(cfg.n_layers):
            var lw = layers[unsafe_offset=l].copy()
            var cache_k = k_cache.unsafe_offset(l * max_ctx * kv_dim)
            var cache_v = v_cache.unsafe_offset(l * max_ctx * kv_dim)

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
            gemm_quant_rows(lw.dtype_k, lw.wk, kv0, kv1, dim, normed, dim, q8, q8_stride, n_tok, k, kv_dim)
            gemm_quant_rows(lw.dtype_v, lw.wv, kv0, kv1, dim, normed, dim, q8, q8_stride, n_tok, v, kv_dim)
            llama_barrier(sh)

            # 3. RoPE and KV-cache writes, split over tokens
            for t in range(t0, t1):
                var pos = Int(positions[unsafe_offset=t])
                var k_row = k.unsafe_offset(t * kv_dim)
                if g3:
                    var q_row = q.unsafe_offset(t * q_dim)
                    rms_norm_per_head(q_row, lw.attn_q_norm, cfg.n_heads, cfg.head_dim, cfg.norm_eps)
                    rms_norm_per_head(k_row, lw.attn_k_norm, cfg.n_kv_heads, cfg.head_dim, cfg.norm_eps)
                    apply_rope_neox(q_row, k_row, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, pos, lw.g4_rope_theta, 1.0)
                else:
                    apply_dense_rope(cfg, q.unsafe_offset(t * q_dim), k_row, pos)
                var slot = Int(kv_slots[unsafe_offset=t]) if by_slot else pos
                unsafe_memcpy(dest=cache_k.unsafe_offset(slot * kv_dim), src=k_row, count=kv_dim)
                unsafe_memcpy(dest=cache_v.unsafe_offset(slot * kv_dim), src=v.unsafe_offset(t * kv_dim), count=kv_dim)
            llama_barrier(sh)  # every key of the batch is cached before any query attends

            # 4. Causal attention, (token, head) pairs interleaved over workers
            var window = cfg.sliding_window
            var slots = attn_slots
            var n_slots = n_attn_slots
            if g3:
                window = cfg.sliding_window if lw.g4_is_swa else 0
                if lw.g4_is_swa and Int(attn_slots_swa) != 0:
                    slots = attn_slots_swa
                    n_slots = n_attn_slots_swa
            var task = wid
            while task < n_tok * cfg.n_heads:
                var t = task // cfg.n_heads
                var h = task % cfg.n_heads
                var pos = Int(positions[unsafe_offset=t])
                var scale = cfg.query_scale if g3 else dense_attn_scale(cfg, pos)
                if by_slot:
                    gqa_decode_head_slots(
                        q.unsafe_offset(t * q_dim), cache_k, cache_v, scores.unsafe_offset(wid * max_ctx),
                        att_out.unsafe_offset(t * q_dim + h * cfg.head_dim), h,
                        slots.unsafe_offset(t * max_ctx), Int(n_slots[unsafe_offset=t]),
                        cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, attn_scale=scale,
                    )
                else:
                    gqa_decode_head(
                        q.unsafe_offset(t * q_dim), cache_k, cache_v, scores.unsafe_offset(wid * max_ctx),
                        att_out.unsafe_offset(t * q_dim + h * cfg.head_dim), h, pos,
                        cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, max_ctx,
                        sliding_window=window, attn_scale=scale,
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
            if g3:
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
                if g3:
                    fused_gelu_mul(g_row, up.unsafe_offset(t * ff), g_row, ff)
                else:
                    fused_silu_mul(g_row, up.unsafe_offset(t * ff), g_row, ff)
                if ff % 256 == 0:
                    quantize_row_q8_k(g_row, q8.unsafe_offset(t * q8_stride), ff)
            llama_barrier(sh)
            if g3:
                gemm_quant_rows(lw.dtype_down, lw.w_down, d0, d1, ff, gate, ff, q8, q8_stride, n_tok, proj, dim)
                llama_barrier(sh)
                _add_normed_rows(x, proj, lw.post_ffw_norm, dim, cfg.norm_eps, t0, t1)
            else:
                gemm_quant_rows(lw.dtype_down, lw.w_down, d0, d1, ff, gate, ff, q8, q8_stride, n_tok, x, dim, add=True)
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
    if g3:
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

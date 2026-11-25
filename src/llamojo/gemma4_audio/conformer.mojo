""" Pure-Mojo Gemma 4 E2B (`gemma4a`) USM Conformer Audio Encoder & Multimodal Projector.

Implements `clip_graph_gemma4a` from `llama.cpp` (`tools/mtmd/models/gemma4a.cpp`):
1. 2x stride-2 Conv2D subsampling (`k=3, pad=1`), channel `LayerNorm`, `ReLU`, and `ClippableLinear` input proj.
2. 12-layer USM Conformer blocks:
   - Half-step Macaron FFN 1 (`RMSNorm -> ClippableLinear -> SiLU -> ClippableLinear -> RMSNorm`)
   - Chunked causal local self-attention (`C=12, P=12, R=13`) with sinusoidal RPE, `q_scale`/`k_scale`,
     `per_dim_scale`/`per_dim_k_scale`, and attention logit softcap `50.0`
   - Causal depthwise Conv1D module (`pre_norm -> pw1 + GLU -> causal dw_conv(k=5) -> post_norm -> SiLU -> pw2`)
   - Half-step Macaron FFN 2 + block output `RMSNorm` (`ln2`)
3. Audio output projection (`1024 -> 1536`) + `soft_emb_norm` + `mm.a.input_projection` (`1536 -> 1536`).
"""

from std.math import sqrt, exp, log, sin, cos, tanh
from std.memory import Pointer, unsafe_memcpy, unsafe_memset_zero
from std.memory.alloc import unsafe_alloc

from ..types import GGMLType, ggml_block_size, ggml_type_size, null_ptr
from ..gguf import rd_u16, rd_f32
from ..backend.isa import f16_to_f32, bf16_to_f32
from ..backend.kernels_quant import dot_quant_row, dequantize_row
from .frontend import Gemma4AudioMel, gemma4_audio_n_tokens_for_frames
from .mmproj import (
    Gemma4AudioTensor,
    Gemma4AudioConfig,
    Gemma4AudioLayerWeights,
    Gemma4AudioMmproj,
)

comptime FloatPtr = Pointer[Float32, MutUntrackedOrigin]
comptime BytePtr = Pointer[UInt8, MutUntrackedOrigin]


# ─── Output Soft Audio Embeddings ────────────────────────────────────────────

struct Gemma4AudioEmbeddings(Movable):
    """Encoded soft audio embeddings (`[n_tokens, dim]` in row-major `[t * dim + d]` layout)."""
    var n_tokens: Int
    var dim: Int
    var data: FloatPtr
    var capacity: Int

    def __init__(out self):
        self.n_tokens = 0
        self.dim = 0
        self.data = null_ptr[Float32]()
        self.capacity = 0

    def resize(mut self, n_tokens: Int, dim: Int):
        self.n_tokens = n_tokens
        self.dim = dim
        var needed = n_tokens * dim
        if needed > self.capacity:
            if Int(self.data) != 0:
                self.data.unsafe_free()
            self.data = unsafe_alloc[Float32](needed)
            self.capacity = needed

    def free(mut self):
        if Int(self.data) != 0:
            self.data.unsafe_free()
            self.data = null_ptr[Float32]()
            self.capacity = 0
            self.n_tokens = 0
            self.dim = 0


# ─── Tensor Decode & ClippableLinear Matmul Helpers ──────────────────────────

@always_inline
def _read_elem_f32(t: Gemma4AudioTensor, idx: Int) -> Float32:
    if t.dtype == GGMLType.F32:
        return rd_f32(t.ptr, idx * 4)
    elif t.dtype == GGMLType.F16:
        return f16_to_f32(rd_u16(t.ptr, idx * 2))
    elif t.dtype == GGMLType.BF16:
        return bf16_to_f32(rd_u16(t.ptr, idx * 2))
    return 0.0


def _decode_tensor_f32(t: Gemma4AudioTensor, dst: FloatPtr, n: Int):
    if not t.is_present() or n <= 0:
        return
    if t.dtype == GGMLType.F32:
        unsafe_memcpy(dest=dst, src=t.as_f32_ptr(), count=n)
    else:
        dequantize_row(t.dtype, t.ptr, dst, n)


@always_inline
def _clamp_f32(val: Float32, lo: Float32, hi: Float32) -> Float32:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


@always_inline
def _silu_f32(x: Float32) -> Float32:
    return x / (Float32(1.0) + exp(-x))


@always_inline
def _sigmoid_f32(x: Float32) -> Float32:
    return Float32(1.0) / (Float32(1.0) + exp(-x))


def gemma4_clippable_matmul(
        out_ptr: FloatPtr,
        w: Gemma4AudioTensor,
        bias: Gemma4AudioTensor,
        x: FloatPtr,
        x_clamped_scratch: FloatPtr,
    ):
    """ Compute `out_ptr[out_dim] = W[out_dim, in_dim] @ clamp(x) + bias`, with optional output clamp."""
    var in_dim = w.ne0
    var out_dim = w.ne1

    var x_in = x
    if w.clamp.has_inp_clamp:
        var lo = w.clamp.inp_min
        var hi = w.clamp.inp_max
        for i in range(in_dim):
            x_clamped_scratch[unsafe_offset=i] = _clamp_f32(x[unsafe_offset=i], lo, hi)
        x_in = x_clamped_scratch

    var blk_sz = Int(ggml_block_size(w.dtype))
    var type_sz = Int(ggml_type_size(w.dtype))
    var bpr = (in_dim // blk_sz) * type_sz
    var has_bias = bias.is_present()
    var has_out_clamp = w.clamp.has_out_clamp
    var out_lo = w.clamp.out_min
    var out_hi = w.clamp.out_max

    for r in range(out_dim):
        var w_row = w.ptr.unsafe_offset(r * bpr)
        var acc = dot_quant_row(w.dtype, w_row, x_in, in_dim)
        if has_out_clamp:
            acc = _clamp_f32(acc, out_lo, out_hi)
        if has_bias:
            acc += _read_elem_f32(bias, r)
        out_ptr[unsafe_offset=r] = acc


def _clippable_matmul_seq(
        out_ptr: FloatPtr,
        w: Gemma4AudioTensor,
        bias: Gemma4AudioTensor,
        x: FloatPtr,
        n_seq: Int,
        x_clamped_scratch: FloatPtr,
    ):
    var in_dim = w.ne0
    var out_dim = w.ne1
    for t in range(n_seq):
        gemma4_clippable_matmul(
            out_ptr.unsafe_offset(t * out_dim),
            w,
            bias,
            x.unsafe_offset(t * in_dim),
            x_clamped_scratch,
        )


def _rms_norm_vec(
        out_ptr: FloatPtr,
        x: FloatPtr,
        w: Gemma4AudioTensor,
        w_scratch: FloatPtr,
        n: Int,
        eps: Float32,
    ):
    var ss: Float64 = 0.0
    for i in range(n):
        var v = Float64(x[unsafe_offset=i])
        ss += v * v
    var inv_rms = Float32(1.0 / sqrt(ss / Float64(n) + Float64(eps)))
    if w.is_present():
        _decode_tensor_f32(w, w_scratch, n)
        for i in range(n):
            out_ptr[unsafe_offset=i] = x[unsafe_offset=i] * inv_rms * w_scratch[unsafe_offset=i]
    else:
        for i in range(n):
            out_ptr[unsafe_offset=i] = x[unsafe_offset=i] * inv_rms


def _rms_norm_seq(
        out_ptr: FloatPtr,
        x: FloatPtr,
        w: Gemma4AudioTensor,
        w_scratch: FloatPtr,
        n_seq: Int,
        n: Int,
        eps: Float32,
    ):
    var has_w = w.is_present()
    if has_w:
        _decode_tensor_f32(w, w_scratch, n)
    for t in range(n_seq):
        var x_t = x.unsafe_offset(t * n)
        var out_t = out_ptr.unsafe_offset(t * n)
        var ss: Float64 = 0.0
        for i in range(n):
            var v = Float64(x_t[unsafe_offset=i])
            ss += v * v
        var inv_rms = Float32(1.0 / sqrt(ss / Float64(n) + Float64(eps)))
        if has_w:
            for i in range(n):
                out_t[unsafe_offset=i] = x_t[unsafe_offset=i] * inv_rms * w_scratch[unsafe_offset=i]
        else:
            for i in range(n):
                out_t[unsafe_offset=i] = x_t[unsafe_offset=i] * inv_rms


def _layer_norm_channels_inplace(
        buf: FloatPtr,
        n_ch: Int,
        n_spatial: Int,
        w: Gemma4AudioTensor,
        w_scratch: FloatPtr,
        eps: Float32,
    ):
    """ Normalize across `n_ch` channels at each spatial coordinate (`buf[c * n_spatial + idx]`)."""
    var has_w = w.is_present()
    if has_w:
        _decode_tensor_f32(w, w_scratch, n_ch)

    for idx in range(n_spatial):
        var mean: Float64 = 0.0
        for c in range(n_ch):
            mean += Float64(buf[unsafe_offset=c * n_spatial + idx])
        mean /= Float64(n_ch)

        var var_sum: Float64 = 0.0
        for c in range(n_ch):
            var d = Float64(buf[unsafe_offset=c * n_spatial + idx]) - mean
            var_sum += d * d
        var inv_std = Float32(1.0 / sqrt(var_sum / Float64(n_ch) + Float64(eps)))

        for c in range(n_ch):
            var off = c * n_spatial + idx
            var normed = (buf[unsafe_offset=off] - Float32(mean)) * inv_std
            if has_w:
                normed *= w_scratch[unsafe_offset=c]
            buf[unsafe_offset=off] = normed


# ─── Sinusoidal Relative Positional Encoding ─────────────────────────────────

def gemma4_sinusoidal_rpe(
        out_pos_emb: FloatPtr,
        n_embd: Int,
        max_past: Int = 12,
    ):
    """ Compute `[max_past + 1, n_embd]` sinusoidal RPE matching `clip.cpp:6096-6110`."""
    var num_timescales = n_embd // 2
    var denom = Float64(num_timescales - 1) if num_timescales > 1 else Float64(1.0)
    var log_timescale_increment = log(Float64(10000.0)) / denom
    var rpe_len = max_past + 1

    for p in range(rpe_len):
        var position = Float64(max_past - p)
        var row_off = p * n_embd
        for i in range(num_timescales):
            var inv_ts = exp(-Float64(i) * log_timescale_increment)
            var scaled = position * inv_ts
            out_pos_emb[unsafe_offset=row_off + i] = Float32(sin(scaled))
            out_pos_emb[unsafe_offset=row_off + i + num_timescales] = Float32(cos(scaled))


# ─── 2D Stride-2 Subsampling Conv Frontend ───────────────────────────────────

def _conv2d_stride2_pad1(
        inp: FloatPtr,
        in_w: Int,
        in_h: Int,
        in_c: Int,
        w: Gemma4AudioTensor,
        bias: Gemma4AudioTensor,
        norm_w: Gemma4AudioTensor,
        eps: Float32,
        out_ptr: FloatPtr,
    ):
    """ Conv2D (`k=3x3, stride=2, pad=1`) + bias + Channel LayerNorm + ReLU.
    GGML weight layout `[KW=3, KH=3, IC, OC]`, tensor layout `[C, H, W]`.
    """
    var kw = w.ne0
    var kh = w.ne1
    var ic = w.ne2
    var oc = w.ne3

    var out_w = (in_w - 1) // 2 + 1
    var out_h = (in_h - 1) // 2 + 1
    var n_spatial_out = out_w * out_h

    var total_w = kw * kh * ic * oc
    var w_f32 = unsafe_alloc[Float32](total_w)
    _decode_tensor_f32(w, w_f32, total_w)

    var has_bias = bias.is_present()
    var bias_f32 = unsafe_alloc[Float32](oc)
    if has_bias:
        _decode_tensor_f32(bias, bias_f32, oc)

    for co in range(oc):
        var b_val = bias_f32[unsafe_offset=co] if has_bias else Float32(0.0)
        var co_out_off = co * n_spatial_out
        var co_w_off = co * ic * kh * kw

        for oh in range(out_h):
            var ih_base = oh * 2 - 1
            for ow in range(out_w):
                var iw_base = ow * 2 - 1
                var acc: Float32 = b_val

                for ci in range(ic):
                    var ci_in_off = ci * in_h * in_w
                    var ci_w_off = co_w_off + ci * kh * kw
                    for ky in range(kh):
                        var ih = ih_base + ky
                        if ih < 0 or ih >= in_h:
                            continue
                        var row_in_off = ci_in_off + ih * in_w
                        var row_w_off = ci_w_off + ky * kw
                        for kx in range(kw):
                            var iw = iw_base + kx
                            if iw >= 0 and iw < in_w:
                                acc += (
                                    inp[unsafe_offset=row_in_off + iw]
                                    * w_f32[unsafe_offset=row_w_off + kx]
                                )

                out_ptr[unsafe_offset=co_out_off + oh * out_w + ow] = acc

    if norm_w.is_present():
        var norm_scratch = unsafe_alloc[Float32](oc)
        _layer_norm_channels_inplace(out_ptr, oc, n_spatial_out, norm_w, norm_scratch, eps)
        norm_scratch.unsafe_free()

    var total_out = oc * n_spatial_out
    for idx in range(total_out):
        if out_ptr[unsafe_offset=idx] < 0.0:
            out_ptr[unsafe_offset=idx] = 0.0

    w_f32.unsafe_free()
    bias_f32.unsafe_free()


def _run_subsampling_conv2d(
        mm: Gemma4AudioMmproj,
        mel: Gemma4AudioMel,
        x_proj_out: FloatPtr,
        x_clamped_scratch: FloatPtr,
    ) -> Int:
    """ Transpose `[n_mel, n_len]` -> `[1, n_len, n_mel]`, run 2x stride-2 Conv2D,
    flatten `[ch * freq, time]` (`t * (W2 * C2) + f * C2 + c`), and apply `a.input_projection`.
    """
    var n_mel = mel.n_mel
    var n_frames = mel.n_len

    # Transpose [n_mel, n_frames] -> [1, n_frames, n_mel] (W = n_mel, H = n_frames, C = 1)
    var buf_in = unsafe_alloc[Float32](n_mel * n_frames)
    for t in range(n_frames):
        for f in range(n_mel):
            buf_in[unsafe_offset=t * n_mel + f] = mel.data[unsafe_offset=f * n_frames + t]

    var w1 = (n_mel - 1) // 2 + 1
    var h1 = (n_frames - 1) // 2 + 1
    var c1 = mm.sscp_conv_w0.ne3
    var buf1 = unsafe_alloc[Float32](c1 * h1 * w1)
    _conv2d_stride2_pad1(
        buf_in,
        n_mel,
        n_frames,
        1,
        mm.sscp_conv_w0,
        mm.sscp_conv_b0,
        mm.sscp_norm_w0,
        mm.config.norm_eps,
        buf1,
    )
    buf_in.unsafe_free()

    var w2 = (w1 - 1) // 2 + 1
    var h2 = (h1 - 1) // 2 + 1
    var c2 = mm.sscp_conv_w1.ne3
    var buf2 = unsafe_alloc[Float32](c2 * h2 * w2)
    _conv2d_stride2_pad1(
        buf1,
        w1,
        h1,
        c1,
        mm.sscp_conv_w1,
        mm.sscp_conv_b1,
        mm.sscp_norm_w1,
        mm.config.norm_eps,
        buf2,
    )
    buf1.unsafe_free()

    # Flatten [c2, h2, w2] -> [h2, w2 * c2] with inner order (c + f * c2), matching gemma4a.cpp:36-37
    var flat_dim = w2 * c2
    var flat = unsafe_alloc[Float32](h2 * flat_dim)
    var n_spatial = h2 * w2
    for t in range(h2):
        for f in range(w2):
            for c in range(c2):
                flat[unsafe_offset=t * flat_dim + f * c2 + c] = buf2[unsafe_offset=c * n_spatial + t * w2 + f]
    buf2.unsafe_free()

    _clippable_matmul_seq(
        x_proj_out,
        mm.sscp_inp_proj_w,
        mm.sscp_inp_proj_b,
        flat,
        h2,
        x_clamped_scratch,
    )
    flat.unsafe_free()
    return h2


# ─── Single Conformer Layer ──────────────────────────────────────────────────

def _run_conformer_ffn(
        residual: FloatPtr,
        n_pos: Int,
        n_embd: Int,
        n_ff: Int,
        eps: Float32,
        res_weight: Float32,
        norm_w: Gemma4AudioTensor,
        up_w: Gemma4AudioTensor,
        up_b: Gemma4AudioTensor,
        down_w: Gemma4AudioTensor,
        down_b: Gemma4AudioTensor,
        post_norm_w: Gemma4AudioTensor,
        tmp_norm: FloatPtr,
        tmp_ff: FloatPtr,
        tmp_out: FloatPtr,
        w_scratch: FloatPtr,
        x_clamped_scratch: FloatPtr,
    ):
    if not norm_w.is_present() or not up_w.is_present() or not down_w.is_present():
        return

    _rms_norm_seq(tmp_norm, residual, norm_w, w_scratch, n_pos, n_embd, eps)
    var ff_dim = up_w.ne1
    for t in range(n_pos):
        var up_ptr = tmp_ff
        gemma4_clippable_matmul(
            up_ptr,
            up_w,
            up_b,
            tmp_norm.unsafe_offset(t * n_embd),
            x_clamped_scratch,
        )
        for i in range(ff_dim):
            up_ptr[unsafe_offset=i] = _silu_f32(up_ptr[unsafe_offset=i])

        var out_t = tmp_out.unsafe_offset(t * n_embd)
        gemma4_clippable_matmul(out_t, down_w, down_b, up_ptr, x_clamped_scratch)

    if post_norm_w.is_present():
        _rms_norm_seq(tmp_out, tmp_out, post_norm_w, w_scratch, n_pos, n_embd, eps)

    var total = n_pos * n_embd
    for i in range(total):
        residual[unsafe_offset=i] += res_weight * tmp_out[unsafe_offset=i]


def _run_conformer_attn(
        residual: FloatPtr,
        n_pos: Int,
        cfg: Gemma4AudioConfig,
        layer: Gemma4AudioLayerWeights,
        pos_emb: FloatPtr,
        q_buf: FloatPtr,
        k_buf: FloatPtr,
        v_buf: FloatPtr,
        rpe_k_buf: FloatPtr,
        tmp_norm: FloatPtr,
        tmp_out: FloatPtr,
        w_scratch: FloatPtr,
        x_clamped_scratch: FloatPtr,
    ):
    if (
        not layer.q_w.is_present()
        or not layer.k_w.is_present()
        or not layer.v_w.is_present()
        or not layer.o_w.is_present()
    ):
        return

    var n_embd = cfg.n_embd
    var n_heads = cfg.n_heads
    var d_head = cfg.head_dim
    var eps = cfg.norm_eps
    var softcap = cfg.attn_logit_cap
    var max_past = cfg.context_left - 1  # 12
    var rpe_len = max_past + 1           # 13

    if layer.attn_pre_norm_w.is_present():
        _rms_norm_seq(tmp_norm, residual, layer.attn_pre_norm_w, w_scratch, n_pos, n_embd, eps)
    else:
        unsafe_memcpy(dest=tmp_norm, src=residual, count=n_pos * n_embd)

    var no_bias = Gemma4AudioTensor()
    _clippable_matmul_seq(q_buf, layer.q_w, no_bias, tmp_norm, n_pos, x_clamped_scratch)
    _clippable_matmul_seq(k_buf, layer.k_w, no_bias, tmp_norm, n_pos, x_clamped_scratch)
    _clippable_matmul_seq(v_buf, layer.v_w, no_bias, tmp_norm, n_pos, x_clamped_scratch)

    # Q & K per-dim scaling matching gemma4a.cpp:85-111
    var ln2 = log(Float64(2.0))
    var q_scale = Float32((1.0 / sqrt(Float64(d_head))) / ln2)
    var k_scale = Float32(log(1.0 + exp(1.0)) / ln2)

    var q_dim_scale = unsafe_alloc[Float32](d_head)
    var k_dim_scale = unsafe_alloc[Float32](d_head)
    if layer.per_dim_scale_w.is_present():
        _decode_tensor_f32(layer.per_dim_scale_w, q_dim_scale, d_head)
        for d in range(d_head):
            q_dim_scale[unsafe_offset=d] *= q_scale
    else:
        for d in range(d_head):
            q_dim_scale[unsafe_offset=d] = q_scale

    if layer.per_dim_k_scale_w.is_present():
        _decode_tensor_f32(layer.per_dim_k_scale_w, k_dim_scale, d_head)
        for d in range(d_head):
            k_dim_scale[unsafe_offset=d] *= k_scale
    else:
        for d in range(d_head):
            k_dim_scale[unsafe_offset=d] = k_scale

    for t in range(n_pos):
        var t_off = t * n_embd
        for h in range(n_heads):
            var h_off = t_off + h * d_head
            for d in range(d_head):
                q_buf[unsafe_offset=h_off + d] *= q_dim_scale[unsafe_offset=d]
                k_buf[unsafe_offset=h_off + d] *= k_dim_scale[unsafe_offset=d]

    q_dim_scale.unsafe_free()
    k_dim_scale.unsafe_free()

    # Relative position K projection: [13, n_embd] -> [13, n_embd]
    var has_rpe = layer.attn_k_rel_w.is_present()
    if has_rpe:
        _clippable_matmul_seq(rpe_k_buf, layer.attn_k_rel_w, no_bias, pos_emb, rpe_len, x_clamped_scratch)

    # Chunked local causal attention (exact window: gk in [max(0, gq - (max_past - 1)), gq])
    var scores = unsafe_alloc[Float32](max_past)
    var probs = unsafe_alloc[Float32](max_past)

    for gq in range(n_pos):
        var gk_start = gq - (max_past - 1)
        if gk_start < 0:
            gk_start = 0
        var win_len = gq - gk_start + 1
        var q_row = q_buf.unsafe_offset(gq * n_embd)
        var out_ctx_row = tmp_norm.unsafe_offset(gq * n_embd)

        for h in range(n_heads):
            var q_h = q_row.unsafe_offset(h * d_head)
            var max_score: Float32 = -1e30

            for wi in range(win_len):
                var gk = gk_start + wi
                var k_h = k_buf.unsafe_offset(gk * n_embd + h * d_head)
                var ac: Float32 = 0.0
                for d in range(d_head):
                    ac += q_h[unsafe_offset=d] * k_h[unsafe_offset=d]

                if has_rpe:
                    var rpe_idx = max_past - (gq - gk)
                    var rpe_h = rpe_k_buf.unsafe_offset(rpe_idx * n_embd + h * d_head)
                    var bd: Float32 = 0.0
                    for d in range(d_head):
                        bd += q_h[unsafe_offset=d] * rpe_h[unsafe_offset=d]
                    ac += bd

                var sc = softcap * tanh(ac / softcap)
                scores[unsafe_offset=wi] = sc
                if sc > max_score:
                    max_score = sc

            var sum_exp: Float32 = 0.0
            for wi in range(win_len):
                var p = exp(scores[unsafe_offset=wi] - max_score)
                probs[unsafe_offset=wi] = p
                sum_exp += p
            var inv_sum = Float32(1.0) / sum_exp

            var out_h = out_ctx_row.unsafe_offset(h * d_head)
            for d in range(d_head):
                var acc: Float32 = 0.0
                for wi in range(win_len):
                    var gk = gk_start + wi
                    var v_val = v_buf[unsafe_offset=gk * n_embd + h * d_head + d]
                    acc += probs[unsafe_offset=wi] * inv_sum * v_val
                out_h[unsafe_offset=d] = acc

    scores.unsafe_free()
    probs.unsafe_free()

    _clippable_matmul_seq(tmp_out, layer.o_w, layer.o_b, tmp_norm, n_pos, x_clamped_scratch)
    if layer.attn_post_norm_w.is_present():
        _rms_norm_seq(tmp_out, tmp_out, layer.attn_post_norm_w, w_scratch, n_pos, n_embd, eps)

    for i in range(n_pos * n_embd):
        residual[unsafe_offset=i] += tmp_out[unsafe_offset=i]


def _run_conformer_conv_module(
        residual: FloatPtr,
        n_pos: Int,
        cfg: Gemma4AudioConfig,
        layer: Gemma4AudioLayerWeights,
        tmp_norm: FloatPtr,
        tmp_pw1: FloatPtr,
        tmp_glu: FloatPtr,
        tmp_dw: FloatPtr,
        tmp_out: FloatPtr,
        w_scratch: FloatPtr,
        x_clamped_scratch: FloatPtr,
    ):
    if (
        not layer.norm_conv_w.is_present()
        or not layer.conv_pw1_w.is_present()
        or not layer.conv_dw_w.is_present()
        or not layer.conv_pw2_w.is_present()
    ):
        return

    var n_embd = cfg.n_embd
    var eps = cfg.norm_eps
    var k_size = cfg.conv_kernel_size  # 5
    var pad_left = k_size - 1          # 4

    # 1. Pre-conv RMSNorm (swapped conv_norm -> norm_conv_w)
    _rms_norm_seq(tmp_norm, residual, layer.norm_conv_w, w_scratch, n_pos, n_embd, eps)

    # 2. Pointwise Conv1 + GLU: [n_embd] -> [2*n_embd] -> [n_embd]
    _clippable_matmul_seq(tmp_pw1, layer.conv_pw1_w, layer.conv_pw1_b, tmp_norm, n_pos, x_clamped_scratch)
    for t in range(n_pos):
        var row = tmp_pw1.unsafe_offset(t * (2 * n_embd))
        var dst = tmp_glu.unsafe_offset(t * n_embd)
        for c in range(n_embd):
            var a = row[unsafe_offset=c]
            var b = row[unsafe_offset=n_embd + c]
            dst[unsafe_offset=c] = a * _sigmoid_f32(b)

    # 3. Causal depthwise Conv1D (k=5, left-pad 4)
    # GGML layout for conv_dw_w: ne0 = k_size (5), ne1 = n_embd (or [5, 1, n_embd])
    var dw_w_f32 = unsafe_alloc[Float32](k_size * n_embd)
    _decode_tensor_f32(layer.conv_dw_w, dw_w_f32, k_size * n_embd)
    var has_dw_b = layer.conv_dw_b.is_present()
    var dw_b_f32 = unsafe_alloc[Float32](n_embd)
    if has_dw_b:
        _decode_tensor_f32(layer.conv_dw_b, dw_b_f32, n_embd)

    for t in range(n_pos):
        var dst = tmp_dw.unsafe_offset(t * n_embd)
        for c in range(n_embd):
            var acc: Float32 = dw_b_f32[unsafe_offset=c] if has_dw_b else Float32(0.0)
            var cw_off = c * k_size
            for j in range(k_size):
                var src_t = t + j - pad_left
                if src_t >= 0 and src_t < n_pos:
                    acc += tmp_glu[unsafe_offset=src_t * n_embd + c] * dw_w_f32[unsafe_offset=cw_off + j]
            dst[unsafe_offset=c] = acc

    dw_w_f32.unsafe_free()
    dw_b_f32.unsafe_free()

    # 4. Post-depthwise RMSNorm (swapped norm_conv -> conv_norm_w) + SiLU + pw2
    if layer.conv_norm_w.is_present():
        _rms_norm_seq(tmp_dw, tmp_dw, layer.conv_norm_w, w_scratch, n_pos, n_embd, eps)

    for i in range(n_pos * n_embd):
        tmp_dw[unsafe_offset=i] = _silu_f32(tmp_dw[unsafe_offset=i])

    _clippable_matmul_seq(tmp_out, layer.conv_pw2_w, layer.conv_pw2_b, tmp_dw, n_pos, x_clamped_scratch)

    for i in range(n_pos * n_embd):
        residual[unsafe_offset=i] += tmp_out[unsafe_offset=i]


# ─── Complete Conformer Forward Pass ─────────────────────────────────────────

def gemma4_audio_encode(
        mm: Gemma4AudioMmproj,
        mel: Gemma4AudioMel,
        mut out_emb: Gemma4AudioEmbeddings,
    ) raises -> Bool:
    """ Encode a `[128, n_frames]` Gemma 4 Log-Mel spectrogram into `[n_pos, proj_dim]` soft audio embeddings."""
    if mel.n_len <= 0 or mel.n_mel <= 0 or Int(mel.data) == 0:
        return False

    var cfg = mm.config.copy()
    var n_pos = gemma4_audio_n_tokens_for_frames(mel.n_len)
    if n_pos <= 0:
        return False

    var n_embd = cfg.n_embd
    var max_ff = cfg.n_ff
    for il in range(cfg.n_layers):
        if mm.layers[il].ff_up_w.ne1 > max_ff:
            max_ff = mm.layers[il].ff_up_w.ne1

    var max_dim = max(n_embd, max(cfg.proj_dim, max(max_ff, mm.sscp_inp_proj_w.ne0)))
    var rpe_len = cfg.context_left  # 13

    # Allocate encoder scratch buffers
    var cur = unsafe_alloc[Float32](n_pos * n_embd)
    var tmp_norm = unsafe_alloc[Float32](n_pos * n_embd)
    var tmp_out = unsafe_alloc[Float32](n_pos * n_embd)
    var tmp_ff = unsafe_alloc[Float32](max_ff)
    var tmp_pw1 = unsafe_alloc[Float32](n_pos * 2 * n_embd)
    var tmp_glu = unsafe_alloc[Float32](n_pos * n_embd)
    var tmp_dw = unsafe_alloc[Float32](n_pos * n_embd)
    var q_buf = unsafe_alloc[Float32](n_pos * n_embd)
    var k_buf = unsafe_alloc[Float32](n_pos * n_embd)
    var v_buf = unsafe_alloc[Float32](n_pos * n_embd)
    var rpe_k_buf = unsafe_alloc[Float32](rpe_len * n_embd)
    var pos_emb = unsafe_alloc[Float32](rpe_len * n_embd)
    var w_scratch = unsafe_alloc[Float32](max_dim)
    var x_clamped_scratch = unsafe_alloc[Float32](max_dim)

    # 1. Subsampling Conv2D + Input Projection
    var actual_pos = _run_subsampling_conv2d(mm, mel, cur, x_clamped_scratch)
    if actual_pos != n_pos:
        n_pos = actual_pos

    # 2. Precompute sinusoidal RPE [13, n_embd]
    gemma4_sinusoidal_rpe(pos_emb, n_embd, cfg.context_left - 1)

    # 3. 12 Conformer Blocks
    for il in range(cfg.n_layers):
        var layer = mm.layers[il].copy()

        # FFN 1 (half-step)
        _run_conformer_ffn(
            cur,
            n_pos,
            n_embd,
            max_ff,
            cfg.norm_eps,
            cfg.residual_weight,
            layer.ff_norm_w,
            layer.ff_up_w,
            layer.ff_up_b,
            layer.ff_down_w,
            layer.ff_down_b,
            layer.ff_post_norm_w,
            tmp_norm,
            tmp_ff,
            tmp_out,
            w_scratch,
            x_clamped_scratch,
        )

        # Chunked local causal self-attention with RPE
        _run_conformer_attn(
            cur,
            n_pos,
            cfg,
            layer,
            pos_emb,
            q_buf,
            k_buf,
            v_buf,
            rpe_k_buf,
            tmp_norm,
            tmp_out,
            w_scratch,
            x_clamped_scratch,
        )

        # Causal depthwise Conv1D module
        _run_conformer_conv_module(
            cur,
            n_pos,
            cfg,
            layer,
            tmp_norm,
            tmp_pw1,
            tmp_glu,
            tmp_dw,
            tmp_out,
            w_scratch,
            x_clamped_scratch,
        )

        # FFN 2 (half-step)
        _run_conformer_ffn(
            cur,
            n_pos,
            n_embd,
            max_ff,
            cfg.norm_eps,
            cfg.residual_weight,
            layer.ff_norm_1_w,
            layer.ff_up_1_w,
            layer.ff_up_1_b,
            layer.ff_down_1_w,
            layer.ff_down_1_b,
            layer.ff_post_norm_1_w,
            tmp_norm,
            tmp_ff,
            tmp_out,
            w_scratch,
            x_clamped_scratch,
        )

        # Block output norm (ln2)
        if layer.ln_2_w.is_present():
            _rms_norm_seq(cur, cur, layer.ln_2_w, w_scratch, n_pos, n_embd, cfg.norm_eps)

    # 4. Audio Output Projection (1024 -> 1536) + Multimodal Embedder
    var out_dim = n_embd
    var cur_proj: FloatPtr = cur
    var owns_proj = False

    if mm.audio_out_proj_w.is_present():
        out_dim = mm.audio_out_proj_w.ne1
        cur_proj = unsafe_alloc[Float32](n_pos * out_dim)
        owns_proj = True
        _clippable_matmul_seq(
            cur_proj,
            mm.audio_out_proj_w,
            mm.audio_out_proj_b,
            cur,
            n_pos,
            x_clamped_scratch,
        )

    # soft_emb_norm (always RMSNorm, multiplied by mm_soft_emb_norm_w if present)
    _rms_norm_seq(cur_proj, cur_proj, mm.mm_soft_emb_norm_w, w_scratch, n_pos, out_dim, cfg.norm_eps)

    var final_dim = out_dim
    if mm.mm_input_proj_w.is_present():
        final_dim = mm.mm_input_proj_w.ne1
        out_emb.resize(n_pos, final_dim)
        var no_bias = Gemma4AudioTensor()
        _clippable_matmul_seq(
            out_emb.data,
            mm.mm_input_proj_w,
            no_bias,
            cur_proj,
            n_pos,
            x_clamped_scratch,
        )
    else:
        out_emb.resize(n_pos, final_dim)
        unsafe_memcpy(dest=out_emb.data, src=cur_proj, count=n_pos * final_dim)

    if owns_proj:
        cur_proj.unsafe_free()

    cur.unsafe_free()
    tmp_norm.unsafe_free()
    tmp_out.unsafe_free()
    tmp_ff.unsafe_free()
    tmp_pw1.unsafe_free()
    tmp_glu.unsafe_free()
    tmp_dw.unsafe_free()
    q_buf.unsafe_free()
    k_buf.unsafe_free()
    v_buf.unsafe_free()
    rpe_k_buf.unsafe_free()
    pos_emb.unsafe_free()
    w_scratch.unsafe_free()
    x_clamped_scratch.unsafe_free()

    return True

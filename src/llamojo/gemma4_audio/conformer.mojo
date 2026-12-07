""" Pure-Mojo USM Conformer Audio Encoder & Zero-Alloc Arena for Gemma 4 E2B (`gemma4a`).

Implements `clip_graph_gemma4a` matching `llama.cpp` `tools/mtmd/models/gemma4a.cpp`
and `tools/mtmd/clip.cpp` with Phase 6 multi-threaded execution and reusable arenas:
- `Gemma4AudioEncoderArena`: pre-allocates Conv2D, Conformer sequence, Q/K/V,
  sinusoidal RPE, and per-worker clamp/attention scratch buffers once and reuses
  them across 30 s chunks with zero steady-state heap allocations.
- `gemma4_clippable_matmul`: `ClippableLinear` matmul with input clamp, quantized/float
  `dot_quant_row`, output clamp, and optional bias addition.
- `gemma4_sinusoidal_rpe`: `[13, n_embd]` relative positional encodings for distances `12..0`.
- `gemma4_audio_encode_with_arena` / `gemma4_audio_encode`: multi-threaded via
  `max.algorithm.parallelize` across Conv2D output channels, channel LayerNorm+ReLU,
  sequence matmuls, RMSNorms, chunked causal RPE self-attention, and causal depthwise Conv1D.
"""

from std.math import sin, cos, exp, log, sqrt, tanh
from std.memory import Pointer, unsafe_memcpy, unsafe_memset_zero
from std.memory.alloc import unsafe_alloc
from std.sys.info import num_performance_cores
from max.algorithm import parallelize

from ..types import GGMLType, ggml_type_size_in_bytes, null_ptr
from ..gguf import BytePtr, rd_u16, rd_f32
from ..backend.isa import f16_to_f32, bf16_to_f32
from ..backend.kernels_quant import dot_quant_row
from .frontend import Gemma4AudioMel, gemma4_audio_n_tokens_for_frames
from .mmproj import Gemma4AudioTensor, Gemma4AudioMmproj

comptime FloatPtr = Pointer[Float32, MutUntrackedOrigin]
comptime GEMMA4_AUDIO_MAX_PAST: Int = 12
comptime GEMMA4_AUDIO_CHUNK_SIZE: Int = 12
comptime GEMMA4_AUDIO_RPE_LEN: Int = 13


# ─── Output Embeddings Container ─────────────────────────────────────────────

struct Gemma4AudioEmbeddings(Movable):
    """ Encoded `[n_tokens, dim]` soft audio embeddings produced by the Conformer + embedder."""
    var n_tokens: Int
    var dim: Int
    var data: FloatPtr
    var capacity: Int

    def __init__(out self):
        """ Initialize an empty audio embedding buffer."""
        self.n_tokens = 0
        self.dim = 0
        self.data = null_ptr[Float32]()
        self.capacity = 0

    def resize(mut self, n_tokens: Int, dim: Int):
        """ Ensure buffer capacity for at least `n_tokens * dim` floats."""
        self.n_tokens = n_tokens
        self.dim = dim
        var needed = n_tokens * dim
        if needed > self.capacity:
            if Int(self.data) != 0:
                self.data.unsafe_free()
            self.data = unsafe_alloc[Float32](needed)
            self.capacity = needed

    def free(mut self):
        """ Free the owned audio embedding buffer and reset dimensions."""
        if Int(self.data) != 0:
            self.data.unsafe_free()
            self.data = null_ptr[Float32]()
        self.capacity = 0
        self.n_tokens = 0
        self.dim = 0


# ─── Zero-Allocation Conformer Scratch Arena ─────────────────────────────────

@always_inline
def _alloc_or_grow(mut ptr: FloatPtr, mut cur_cap: Int, needed: Int):
    """ Grow `ptr` capacity to at least `needed` Float32 elements."""
    if needed > cur_cap:
        if Int(ptr) != 0:
            ptr.unsafe_free()
        ptr = unsafe_alloc[Float32](needed)
        cur_cap = needed


@always_inline
def _free_float_buf(mut ptr: FloatPtr, mut cur_cap: Int):
    """ Free `ptr` if non-null and reset `cur_cap` to zero."""
    if Int(ptr) != 0:
        ptr.unsafe_free()
        ptr = null_ptr[Float32]()
    cur_cap = 0


struct Gemma4AudioEncoderArena(Movable):
    """ Reusable pre-allocated scratch arena for `gemma4_audio_encode_with_arena`."""
    var alloc_count: Int

    var max_mel: Int
    var max_frames: Int
    var max_pos: Int
    var max_n_embd: Int
    var max_n_ff: Int
    var max_proj_dim: Int
    var max_c0: Int
    var max_c1: Int
    var max_flat: Int
    var max_workers: Int
    var max_in_dim: Int
    var max_rpe_len: Int
    var rpe_n_embd: Int

    # Subsampling buffers
    var sscp_in: FloatPtr
    var cap_sscp_in: Int
    var sscp_c0: FloatPtr
    var cap_sscp_c0: Int
    var sscp_c1: FloatPtr
    var cap_sscp_c1: Int
    var sscp_flat: FloatPtr
    var cap_sscp_flat: Int

    # Unpacked Conv2D / 1D norm / Conv1D weight scratch buffers
    var conv_w_buf: FloatPtr
    var cap_conv_w: Int
    var conv_b_buf: FloatPtr
    var cap_conv_b: Int
    var conv_norm_buf: FloatPtr
    var cap_conv_norm: Int
    var norm_w_buf: FloatPtr
    var cap_norm_w: Int
    var dw_w_buf: FloatPtr
    var cap_dw_w: Int
    var dw_b_buf: FloatPtr
    var cap_dw_b: Int

    # Conformer sequence buffers
    var cur: FloatPtr
    var cap_cur: Int
    var cur_proj: FloatPtr
    var cap_cur_proj: Int
    var tmp_norm: FloatPtr
    var cap_tmp_norm: Int
    var tmp_out: FloatPtr
    var cap_tmp_out: Int
    var tmp_ff: FloatPtr
    var cap_tmp_ff: Int
    var tmp_pw1: FloatPtr
    var cap_tmp_pw1: Int
    var tmp_glu: FloatPtr
    var cap_tmp_glu: Int
    var tmp_dw: FloatPtr
    var cap_tmp_dw: Int

    # Attention & RPE buffers
    var q_buf: FloatPtr
    var cap_q: Int
    var k_buf: FloatPtr
    var cap_k: Int
    var v_buf: FloatPtr
    var cap_v: Int
    var rpe_k_buf: FloatPtr
    var cap_rpe_k: Int
    var pos_emb: FloatPtr
    var cap_pos_emb: Int
    var q_dim_scale: FloatPtr
    var cap_q_dim_scale: Int
    var k_dim_scale: FloatPtr
    var cap_k_dim_scale: Int

    # Per-worker scratch buffers
    var x_clamped_scratch: FloatPtr
    var cap_x_clamped: Int
    var attn_scores: FloatPtr
    var cap_attn_scores: Int
    var attn_probs: FloatPtr
    var cap_attn_probs: Int

    def __init__(out self):
        """ Initialize an empty zero-allocation Conformer scratch arena."""
        self.alloc_count = 0
        self.max_mel = 0
        self.max_frames = 0
        self.max_pos = 0
        self.max_n_embd = 0
        self.max_n_ff = 0
        self.max_proj_dim = 0
        self.max_c0 = 0
        self.max_c1 = 0
        self.max_flat = 0
        self.max_workers = 0
        self.max_in_dim = 0
        self.max_rpe_len = 0
        self.rpe_n_embd = 0

        self.sscp_in = null_ptr[Float32]()
        self.cap_sscp_in = 0
        self.sscp_c0 = null_ptr[Float32]()
        self.cap_sscp_c0 = 0
        self.sscp_c1 = null_ptr[Float32]()
        self.cap_sscp_c1 = 0
        self.sscp_flat = null_ptr[Float32]()
        self.cap_sscp_flat = 0

        self.conv_w_buf = null_ptr[Float32]()
        self.cap_conv_w = 0
        self.conv_b_buf = null_ptr[Float32]()
        self.cap_conv_b = 0
        self.conv_norm_buf = null_ptr[Float32]()
        self.cap_conv_norm = 0
        self.norm_w_buf = null_ptr[Float32]()
        self.cap_norm_w = 0
        self.dw_w_buf = null_ptr[Float32]()
        self.cap_dw_w = 0
        self.dw_b_buf = null_ptr[Float32]()
        self.cap_dw_b = 0

        self.cur = null_ptr[Float32]()
        self.cap_cur = 0
        self.cur_proj = null_ptr[Float32]()
        self.cap_cur_proj = 0
        self.tmp_norm = null_ptr[Float32]()
        self.cap_tmp_norm = 0
        self.tmp_out = null_ptr[Float32]()
        self.cap_tmp_out = 0
        self.tmp_ff = null_ptr[Float32]()
        self.cap_tmp_ff = 0
        self.tmp_pw1 = null_ptr[Float32]()
        self.cap_tmp_pw1 = 0
        self.tmp_glu = null_ptr[Float32]()
        self.cap_tmp_glu = 0
        self.tmp_dw = null_ptr[Float32]()
        self.cap_tmp_dw = 0

        self.q_buf = null_ptr[Float32]()
        self.cap_q = 0
        self.k_buf = null_ptr[Float32]()
        self.cap_k = 0
        self.v_buf = null_ptr[Float32]()
        self.cap_v = 0
        self.rpe_k_buf = null_ptr[Float32]()
        self.cap_rpe_k = 0
        self.pos_emb = null_ptr[Float32]()
        self.cap_pos_emb = 0
        self.q_dim_scale = null_ptr[Float32]()
        self.cap_q_dim_scale = 0
        self.k_dim_scale = null_ptr[Float32]()
        self.cap_k_dim_scale = 0

        self.x_clamped_scratch = null_ptr[Float32]()
        self.cap_x_clamped = 0
        self.attn_scores = null_ptr[Float32]()
        self.cap_attn_scores = 0
        self.attn_probs = null_ptr[Float32]()
        self.cap_attn_probs = 0

    def ensure_capacity( mut self,
            mm: Gemma4AudioMmproj,
            n_mel: Int,
            n_frames: Int,
            n_pos: Int,
            n_workers: Int,
        ):
        """ Ensure all Conformer scratch buffers accommodate the given audio dimensions and worker count."""
        var n_embd = mm.config.n_embd
        var n_ff = mm.config.n_ff
        var head_dim = mm.config.head_dim

        var mid_proj_dim = (
            mm.audio_out_proj_w.ne1 if mm.audio_out_proj_w.is_present() and mm.audio_out_proj_w.ne1 > 0 else n_embd
        )
        var out_proj_dim = (
            mm.mm_input_proj_w.ne1 if mm.mm_input_proj_w.is_present() and mm.mm_input_proj_w.ne1 > 0 else mid_proj_dim
        )
        var proj_dim = max(mm.config.proj_dim, max(mid_proj_dim, out_proj_dim))

        var c0 = mm.sscp_conv_w0.ne3 if mm.sscp_conv_w0.ne3 > 0 else 1
        var c1 = mm.sscp_conv_w1.ne3 if mm.sscp_conv_w1.ne3 > 0 else 1

        var h1 = (n_frames - 1) // 2 + 1
        var w1 = (n_mel - 1) // 2 + 1
        var h2 = (h1 - 1) // 2 + 1
        var w2 = (w1 - 1) // 2 + 1
        var flat_dim = w2 * c1

        var in_dim = max(max(flat_dim, n_embd), max(n_ff, proj_dim))
        var conv_k0 = 9 * 1 * c0
        var conv_k1 = 9 * c0 * c1
        var conv_w_need = max(conv_k0, conv_k1)
        var conv_ch_need = max(c0, c1)
        var norm_w_need = max(n_embd, proj_dim)
        var conv_dw_k = mm.config.conv_kernel_size if mm.config.conv_kernel_size > 0 else 5

        var need_sscp_in = n_frames * n_mel
        var need_sscp_c0 = c0 * h1 * w1
        var need_sscp_c1 = c1 * h2 * w2
        var need_sscp_flat = n_pos * flat_dim
        var need_seq_embd = n_pos * n_embd
        var need_seq_proj = n_pos * proj_dim
        var need_seq_ff = n_pos * n_ff
        var need_seq_pw1 = n_pos * (n_embd * 2)
        var need_rpe = GEMMA4_AUDIO_RPE_LEN * n_embd
        var need_dw_w = conv_dw_k * n_embd
        var need_x_clamp = n_workers * in_dim
        var need_scores = n_workers * 16

        var grew = (
            need_sscp_in > self.cap_sscp_in
            or need_sscp_c0 > self.cap_sscp_c0
            or need_sscp_c1 > self.cap_sscp_c1
            or need_sscp_flat > self.cap_sscp_flat
            or conv_w_need > self.cap_conv_w
            or conv_ch_need > self.cap_conv_b
            or conv_ch_need > self.cap_conv_norm
            or norm_w_need > self.cap_norm_w
            or need_dw_w > self.cap_dw_w
            or n_embd > self.cap_dw_b
            or need_seq_embd > self.cap_cur
            or need_seq_proj > self.cap_cur_proj
            or need_seq_embd > self.cap_tmp_norm
            or need_seq_embd > self.cap_tmp_out
            or need_seq_ff > self.cap_tmp_ff
            or need_seq_pw1 > self.cap_tmp_pw1
            or need_seq_embd > self.cap_tmp_glu
            or need_seq_embd > self.cap_tmp_dw
            or need_seq_embd > self.cap_q
            or need_seq_embd > self.cap_k
            or need_seq_embd > self.cap_v
            or need_rpe > self.cap_rpe_k
            or need_rpe > self.cap_pos_emb
            or head_dim > self.cap_q_dim_scale
            or head_dim > self.cap_k_dim_scale
            or need_x_clamp > self.cap_x_clamped
            or need_scores > self.cap_attn_scores
            or need_scores > self.cap_attn_probs
        )
        if grew:
            self.alloc_count += 1

        _alloc_or_grow(self.sscp_in, self.cap_sscp_in, need_sscp_in)
        _alloc_or_grow(self.sscp_c0, self.cap_sscp_c0, need_sscp_c0)
        _alloc_or_grow(self.sscp_c1, self.cap_sscp_c1, need_sscp_c1)
        _alloc_or_grow(self.sscp_flat, self.cap_sscp_flat, need_sscp_flat)
        _alloc_or_grow(self.conv_w_buf, self.cap_conv_w, conv_w_need)
        _alloc_or_grow(self.conv_b_buf, self.cap_conv_b, conv_ch_need)
        _alloc_or_grow(self.conv_norm_buf, self.cap_conv_norm, conv_ch_need)
        _alloc_or_grow(self.norm_w_buf, self.cap_norm_w, norm_w_need)
        _alloc_or_grow(self.dw_w_buf, self.cap_dw_w, need_dw_w)
        _alloc_or_grow(self.dw_b_buf, self.cap_dw_b, n_embd)
        _alloc_or_grow(self.cur, self.cap_cur, need_seq_embd)
        _alloc_or_grow(self.cur_proj, self.cap_cur_proj, need_seq_proj)
        _alloc_or_grow(self.tmp_norm, self.cap_tmp_norm, need_seq_embd)
        _alloc_or_grow(self.tmp_out, self.cap_tmp_out, need_seq_embd)
        _alloc_or_grow(self.tmp_ff, self.cap_tmp_ff, need_seq_ff)
        _alloc_or_grow(self.tmp_pw1, self.cap_tmp_pw1, need_seq_pw1)
        _alloc_or_grow(self.tmp_glu, self.cap_tmp_glu, need_seq_embd)
        _alloc_or_grow(self.tmp_dw, self.cap_tmp_dw, need_seq_embd)
        _alloc_or_grow(self.q_buf, self.cap_q, need_seq_embd)
        _alloc_or_grow(self.k_buf, self.cap_k, need_seq_embd)
        _alloc_or_grow(self.v_buf, self.cap_v, need_seq_embd)
        _alloc_or_grow(self.rpe_k_buf, self.cap_rpe_k, need_rpe)
        _alloc_or_grow(self.pos_emb, self.cap_pos_emb, need_rpe)
        _alloc_or_grow(self.q_dim_scale, self.cap_q_dim_scale, head_dim)
        _alloc_or_grow(self.k_dim_scale, self.cap_k_dim_scale, head_dim)
        _alloc_or_grow(self.x_clamped_scratch, self.cap_x_clamped, need_x_clamp)
        _alloc_or_grow(self.attn_scores, self.cap_attn_scores, need_scores)
        _alloc_or_grow(self.attn_probs, self.cap_attn_probs, need_scores)

        self.max_mel = max(self.max_mel, n_mel)
        self.max_frames = max(self.max_frames, n_frames)
        self.max_pos = max(self.max_pos, n_pos)
        self.max_n_embd = max(self.max_n_embd, n_embd)
        self.max_n_ff = max(self.max_n_ff, n_ff)
        self.max_proj_dim = max(self.max_proj_dim, proj_dim)
        self.max_c0 = max(self.max_c0, c0)
        self.max_c1 = max(self.max_c1, c1)
        self.max_flat = max(self.max_flat, flat_dim)
        self.max_workers = max(self.max_workers, n_workers)
        self.max_in_dim = max(self.max_in_dim, in_dim)
        self.max_rpe_len = GEMMA4_AUDIO_RPE_LEN

        if self.rpe_n_embd != n_embd:
            gemma4_sinusoidal_rpe(self.pos_emb, n_embd, GEMMA4_AUDIO_MAX_PAST)
            self.rpe_n_embd = n_embd

    def free(mut self):
        """ Release all scratchpad buffers owned by the Conformer arena."""
        _free_float_buf(self.sscp_in, self.cap_sscp_in)
        _free_float_buf(self.sscp_c0, self.cap_sscp_c0)
        _free_float_buf(self.sscp_c1, self.cap_sscp_c1)
        _free_float_buf(self.sscp_flat, self.cap_sscp_flat)
        _free_float_buf(self.conv_w_buf, self.cap_conv_w)
        _free_float_buf(self.conv_b_buf, self.cap_conv_b)
        _free_float_buf(self.conv_norm_buf, self.cap_conv_norm)
        _free_float_buf(self.norm_w_buf, self.cap_norm_w)
        _free_float_buf(self.dw_w_buf, self.cap_dw_w)
        _free_float_buf(self.dw_b_buf, self.cap_dw_b)
        _free_float_buf(self.cur, self.cap_cur)
        _free_float_buf(self.cur_proj, self.cap_cur_proj)
        _free_float_buf(self.tmp_norm, self.cap_tmp_norm)
        _free_float_buf(self.tmp_out, self.cap_tmp_out)
        _free_float_buf(self.tmp_ff, self.cap_tmp_ff)
        _free_float_buf(self.tmp_pw1, self.cap_tmp_pw1)
        _free_float_buf(self.tmp_glu, self.cap_tmp_glu)
        _free_float_buf(self.tmp_dw, self.cap_tmp_dw)
        _free_float_buf(self.q_buf, self.cap_q)
        _free_float_buf(self.k_buf, self.cap_k)
        _free_float_buf(self.v_buf, self.cap_v)
        _free_float_buf(self.rpe_k_buf, self.cap_rpe_k)
        _free_float_buf(self.pos_emb, self.cap_pos_emb)
        _free_float_buf(self.q_dim_scale, self.cap_q_dim_scale)
        _free_float_buf(self.k_dim_scale, self.cap_k_dim_scale)
        _free_float_buf(self.x_clamped_scratch, self.cap_x_clamped)
        _free_float_buf(self.attn_scores, self.cap_attn_scores)
        _free_float_buf(self.attn_probs, self.cap_attn_probs)

        self.alloc_count = 0
        self.max_mel = 0
        self.max_frames = 0
        self.max_pos = 0
        self.max_n_embd = 0
        self.max_n_ff = 0
        self.max_proj_dim = 0
        self.max_c0 = 0
        self.max_c1 = 0
        self.max_flat = 0
        self.max_workers = 0
        self.max_in_dim = 0
        self.max_rpe_len = 0
        self.rpe_n_embd = 0


# ─── Tensor Unpacking Helpers ────────────────────────────────────────────────

@always_inline
def _read_elem_f32(ptr: BytePtr, dtype: UInt32, idx: Int) -> Float32:
    """ Read element `idx` as Float32 from an F32, F16, or BF16 buffer."""
    if dtype == GGMLType.F32:
        return ptr.unsafe_bitcast[Float32]()[unsafe_offset=idx]
    elif dtype == GGMLType.F16:
        return f16_to_f32(rd_u16(ptr, idx * 2))
    elif dtype == GGMLType.BF16:
        return bf16_to_f32(rd_u16(ptr, idx * 2))
    return ptr.unsafe_bitcast[Float32]()[unsafe_offset=idx]


def _unpack_tensor_f32(t: Gemma4AudioTensor, dst: FloatPtr, count: Int) raises:
    """ Unpack `count` elements from `t` (F32, F16, or BF16) into `dst`."""
    if not t.is_present():
        return
    if t.dtype == GGMLType.F32:
        unsafe_memcpy(dest=dst, src=t.as_f32_ptr(), count=count)
    elif t.dtype == GGMLType.F16:
        for i in range(count):
            dst[unsafe_offset=i] = f16_to_f32(rd_u16(t.ptr, i * 2))
    elif t.dtype == GGMLType.BF16:
        for i in range(count):
            dst[unsafe_offset=i] = bf16_to_f32(rd_u16(t.ptr, i * 2))
    else:
        raise Error("Unsupported tensor dtype for float32 unpack: " + String(t.dtype))


# ─── Public ClippableLinear & Sinusoidal RPE Kernels ─────────────────────────

def gemma4_clippable_matmul(
        out_ptr: FloatPtr,
        w: Gemma4AudioTensor,
        bias: Gemma4AudioTensor,
        x: FloatPtr,
        x_clamped_scratch: FloatPtr,
    ) raises:
    """ Apply `ClippableLinear` (optional input clamp -> quantized/float matmul -> optional output clamp -> optional bias)."""
    var n_in = w.ne0
    var n_out = w.ne1
    var src_x = x

    if w.clamp.has_inp_clamp:
        var cmin = w.clamp.inp_min
        var cmax = w.clamp.inp_max
        for i in range(n_in):
            var v = x[unsafe_offset=i]
            if v < cmin:
                v = cmin
            elif v > cmax:
                v = cmax
            x_clamped_scratch[unsafe_offset=i] = v
        src_x = x_clamped_scratch

    var row_bytes = Int(ggml_type_size_in_bytes(w.dtype, UInt64(n_in)))
    var has_out_clamp = w.clamp.has_out_clamp
    var out_min = w.clamp.out_min
    var out_max = w.clamp.out_max
    var has_bias = bias.is_present()
    var b_ptr = bias.ptr
    var b_dtype = bias.dtype
    var w_ptr = w.ptr
    var w_dtype = w.dtype

    for r in range(n_out):
        var val = dot_quant_row(w_dtype, w_ptr.unsafe_offset(r * row_bytes), src_x, n_in)
        if has_out_clamp:
            if val < out_min:
                val = out_min
            elif val > out_max:
                val = out_max
        if has_bias:
            val += _read_elem_f32(b_ptr, b_dtype, r)
        out_ptr[unsafe_offset=r] = val


def gemma4_sinusoidal_rpe(
        out_pos_emb: FloatPtr,
        n_embd: Int,
        max_past: Int = 12,
    ):
    """ Compute `[max_past + 1, n_embd]` sinusoidal relative positional encodings for distances `[max_past .. 0]`."""
    var rpe_len = max_past + 1
    var num_timescales = n_embd // 2
    var denom = Float64(num_timescales - 1 if num_timescales > 1 else 1)
    var log_timescale_increment = log(Float64(10000.0)) / denom

    for p in range(rpe_len):
        var pos = Float64(max_past - p)
        var row_ptr = out_pos_emb.unsafe_offset(p * n_embd)
        for i in range(num_timescales):
            var inv_ts = exp(-Float64(i) * log_timescale_increment)
            var scaled = pos * inv_ts
            row_ptr[unsafe_offset=i] = Float32(sin(scaled))
            row_ptr[unsafe_offset=i + num_timescales] = Float32(cos(scaled))


# ─── Multi-Threaded Parallel Primitives ──────────────────────────────────────

def _clippable_matmul_seq_mt(
        out_seq: FloatPtr,
        w: Gemma4AudioTensor,
        bias: Gemma4AudioTensor,
        x_seq: FloatPtr,
        n_seq: Int,
        n_in: Int,
        n_out: Int,
        x_clamped_scratch: FloatPtr,
        worker_stride: Int,
        n_workers: Int,
    ):
    """ Run multi-threaded `ClippableLinear` matrix multiplication across `n_seq` tokens."""
    var w_ptr = w.ptr
    var w_dtype = w.dtype
    var row_bytes = Int(ggml_type_size_in_bytes(w_dtype, UInt64(n_in)))
    var has_inp_clamp = w.clamp.has_inp_clamp
    var inp_min = w.clamp.inp_min
    var inp_max = w.clamp.inp_max
    var has_out_clamp = w.clamp.has_out_clamp
    var out_min = w.clamp.out_min
    var out_max = w.clamp.out_max
    var has_bias = bias.is_present()
    var b_ptr = bias.ptr
    var b_dtype = bias.dtype

    var nw = n_workers if n_seq > n_workers else n_seq
    if nw < 1:
        nw = 1

    def worker_fn(wid: Int) {imm}:
        var scratch = x_clamped_scratch.unsafe_offset(wid * worker_stride)
        var t = wid
        while t < n_seq:
            var x_row = x_seq.unsafe_offset(t * n_in)
            var out_row = out_seq.unsafe_offset(t * n_out)
            var src_x = x_row
            if has_inp_clamp:
                for i in range(n_in):
                    var v = x_row[unsafe_offset=i]
                    if v < inp_min:
                        v = inp_min
                    elif v > inp_max:
                        v = inp_max
                    scratch[unsafe_offset=i] = v
                src_x = scratch

            for r in range(n_out):
                var val = dot_quant_row(w_dtype, w_ptr.unsafe_offset(r * row_bytes), src_x, n_in)
                if has_out_clamp:
                    if val < out_min:
                        val = out_min
                    elif val > out_max:
                        val = out_max
                if has_bias:
                    val += _read_elem_f32(b_ptr, b_dtype, r)
                out_row[unsafe_offset=r] = val
            t += nw

    if nw == 1:
        worker_fn(0)
    else:
        parallelize(worker_fn, nw, nw)


def _rms_norm_seq_mt(
        out_seq: FloatPtr,
        x_seq: FloatPtr,
        w_f32: FloatPtr,
        has_w: Bool,
        n_seq: Int,
        dim: Int,
        eps: Float32,
        n_workers: Int,
    ):
    """ Apply RMS normalization in parallel across `n_seq` positions."""
    var nw = n_workers if n_seq > n_workers else n_seq
    if nw < 1:
        nw = 1
    var inv_dim = Float32(1.0) / Float32(dim)

    def worker_fn(wid: Int) {imm}:
        var t = wid
        while t < n_seq:
            var xr = x_seq.unsafe_offset(t * dim)
            var orow = out_seq.unsafe_offset(t * dim)
            var ss: Float32 = 0.0
            for d in range(dim):
                var v = xr[unsafe_offset=d]
                ss += v * v
            var inv = Float32(1.0) / sqrt(ss * inv_dim + eps)
            if has_w:
                for d in range(dim):
                    orow[unsafe_offset=d] = xr[unsafe_offset=d] * inv * w_f32[unsafe_offset=d]
            else:
                for d in range(dim):
                    orow[unsafe_offset=d] = xr[unsafe_offset=d] * inv
            t += nw

    if nw == 1:
        worker_fn(0)
    else:
        parallelize(worker_fn, nw, nw)


def _conv2d_stride2_pad1_relu_norm_mt(
        out_c_h_w: FloatPtr,
        in_c_h_w: FloatPtr,
        w_f32: FloatPtr,
        b_f32: FloatPtr,
        has_b: Bool,
        norm_w_f32: FloatPtr,
        has_norm_w: Bool,
        c_in: Int,
        h_in: Int,
        w_in: Int,
        c_out: Int,
        eps: Float32,
        n_workers: Int,
    ):
    """ Run stride-2 pad-1 Conv2D followed by layer norm and ReLU across `c_out` channels."""
    var h_out = (h_in - 1) // 2 + 1
    var w_out = (w_in - 1) // 2 + 1
    var hw_in = h_in * w_in
    var hw_out = h_out * w_out

    var nw_conv = n_workers if c_out > n_workers else c_out
    if nw_conv < 1:
        nw_conv = 1

    def conv_worker(wid: Int) {imm}:
        var oc = wid
        while oc < c_out:
            var b_val = b_f32[unsafe_offset=oc] if has_b else Float32(0.0)
            var out_plane = out_c_h_w.unsafe_offset(oc * hw_out)
            var w_oc = w_f32.unsafe_offset(oc * c_in * 9)

            for oy in range(h_out):
                var iy0 = oy * 2 - 1
                var out_row = out_plane.unsafe_offset(oy * w_out)
                for ox in range(w_out):
                    var ix0 = ox * 2 - 1
                    var acc = b_val
                    for ic in range(c_in):
                        var in_plane = in_c_h_w.unsafe_offset(ic * hw_in)
                        var w_ic = w_oc.unsafe_offset(ic * 9)
                        for ky in range(3):
                            var iy = iy0 + ky
                            if iy >= 0 and iy < h_in:
                                var in_row = in_plane.unsafe_offset(iy * w_in)
                                var w_ky = w_ic.unsafe_offset(ky * 3)
                                for kx in range(3):
                                    var ix = ix0 + kx
                                    if ix >= 0 and ix < w_in:
                                        acc += in_row[unsafe_offset=ix] * w_ky[unsafe_offset=kx]
                    out_row[unsafe_offset=ox] = acc
            oc += nw_conv

    if nw_conv == 1:
        conv_worker(0)
    else:
        parallelize(conv_worker, nw_conv, nw_conv)

    # Channel LayerNorm(eps) + ReLU across spatial positions s in [0 .. hw_out)
    var nw_ln = n_workers if hw_out > n_workers else hw_out
    if nw_ln < 1:
        nw_ln = 1
    var inv_c = Float32(1.0) / Float32(c_out)

    def ln_relu_worker(wid: Int) {imm}:
        var s = wid
        while s < hw_out:
            if has_norm_w:
                var sum_v: Float32 = 0.0
                for c in range(c_out):
                    sum_v += out_c_h_w[unsafe_offset=c * hw_out + s]
                var mean = sum_v * inv_c
                var var_acc: Float32 = 0.0
                for c in range(c_out):
                    var d = out_c_h_w[unsafe_offset=c * hw_out + s] - mean
                    var_acc += d * d
                var inv_std = Float32(1.0) / sqrt(var_acc * inv_c + eps)
                for c in range(c_out):
                    var idx = c * hw_out + s
                    var val = (out_c_h_w[unsafe_offset=idx] - mean) * inv_std * norm_w_f32[unsafe_offset=c]
                    if val < 0.0:
                        val = Float32(0.0)
                    out_c_h_w[unsafe_offset=idx] = val
            else:
                for c in range(c_out):
                    var idx = c * hw_out + s
                    if out_c_h_w[unsafe_offset=idx] < 0.0:
                        out_c_h_w[unsafe_offset=idx] = Float32(0.0)
            s += nw_ln

    if nw_ln == 1:
        ln_relu_worker(0)
    else:
        parallelize(ln_relu_worker, nw_ln, nw_ln)


def _silu_inplace_mt(buf: FloatPtr, n_elems: Int, n_workers: Int):
    """ Apply SiLU activation in-place over `n_elems` elements in parallel."""
    var nw = n_workers if n_elems > n_workers * 256 else 1
    if nw < 1:
        nw = 1

    def worker_fn(wid: Int) {imm}:
        var chunk = (n_elems + nw - 1) // nw
        var start = wid * chunk
        var end = start + chunk
        if end > n_elems:
            end = n_elems
        for i in range(start, end):
            var v = buf[unsafe_offset=i]
            buf[unsafe_offset=i] = v / (Float32(1.0) + exp(-v))

    if nw == 1:
        worker_fn(0)
    else:
        parallelize(worker_fn, nw, nw)


def _add_scaled_residual_mt(
        residual: FloatPtr,
        delta: FloatPtr,
        scale: Float32,
        n_elems: Int,
        n_workers: Int,
    ):
    """ Accumulate `residual[i] += scale * delta[i]` in parallel."""
    var nw = n_workers if n_elems > n_workers * 256 else 1
    if nw < 1:
        nw = 1

    def worker_fn(wid: Int) {imm}:
        var chunk = (n_elems + nw - 1) // nw
        var start = wid * chunk
        var end = start + chunk
        if end > n_elems:
            end = n_elems
        for i in range(start, end):
            residual[unsafe_offset=i] += scale * delta[unsafe_offset=i]

    if nw == 1:
        worker_fn(0)
    else:
        parallelize(worker_fn, nw, nw)


def _run_conformer_ffn(
        residual: FloatPtr,
        mut arena: Gemma4AudioEncoderArena,
        norm_w: Gemma4AudioTensor,
        up_w: Gemma4AudioTensor,
        up_b: Gemma4AudioTensor,
        down_w: Gemma4AudioTensor,
        down_b: Gemma4AudioTensor,
        post_norm_w: Gemma4AudioTensor,
        n_pos: Int,
        n_embd: Int,
        n_ff: Int,
        eps: Float32,
        res_weight: Float32,
        n_workers: Int,
    ) raises:
    """ Execute one half-step Conformer feed-forward block with residual scaling."""
    _unpack_tensor_f32(norm_w, arena.norm_w_buf, n_embd)
    _rms_norm_seq_mt(
        arena.tmp_norm,
        residual,
        arena.norm_w_buf,
        norm_w.is_present(),
        n_pos,
        n_embd,
        eps,
        n_workers,
    )
    _clippable_matmul_seq_mt(
        arena.tmp_ff,
        up_w,
        up_b,
        arena.tmp_norm,
        n_pos,
        n_embd,
        n_ff,
        arena.x_clamped_scratch,
        arena.max_in_dim,
        n_workers,
    )
    _silu_inplace_mt(arena.tmp_ff, n_pos * n_ff, n_workers)
    _clippable_matmul_seq_mt(
        arena.tmp_out,
        down_w,
        down_b,
        arena.tmp_ff,
        n_pos,
        n_ff,
        n_embd,
        arena.x_clamped_scratch,
        arena.max_in_dim,
        n_workers,
    )
    if post_norm_w.is_present():
        _unpack_tensor_f32(post_norm_w, arena.norm_w_buf, n_embd)
        _rms_norm_seq_mt(
            arena.tmp_norm,
            arena.tmp_out,
            arena.norm_w_buf,
            True,
            n_pos,
            n_embd,
            eps,
            n_workers,
        )
        _add_scaled_residual_mt(residual, arena.tmp_norm, res_weight, n_pos * n_embd, n_workers)
    else:
        _add_scaled_residual_mt(residual, arena.tmp_out, res_weight, n_pos * n_embd, n_workers)


def _run_conformer_attn(
        residual: FloatPtr,
        mut arena: Gemma4AudioEncoderArena,
        pre_norm_w: Gemma4AudioTensor,
        q_w: Gemma4AudioTensor,
        k_w: Gemma4AudioTensor,
        v_w: Gemma4AudioTensor,
        per_dim_scale_w: Gemma4AudioTensor,
        per_dim_k_scale_w: Gemma4AudioTensor,
        attn_k_rel_w: Gemma4AudioTensor,
        o_w: Gemma4AudioTensor,
        o_b: Gemma4AudioTensor,
        post_norm_w: Gemma4AudioTensor,
        n_pos: Int,
        n_embd: Int,
        n_heads: Int,
        head_dim: Int,
        eps: Float32,
        softcap: Float32,
        n_workers: Int,
    ) raises:
    """ Execute chunked local causal self-attention with relative positional bias and softcap."""
    var norm_src = residual
    if pre_norm_w.is_present():
        _unpack_tensor_f32(pre_norm_w, arena.norm_w_buf, n_embd)
        _rms_norm_seq_mt(
            arena.tmp_norm,
            residual,
            arena.norm_w_buf,
            True,
            n_pos,
            n_embd,
            eps,
            n_workers,
        )
        norm_src = arena.tmp_norm

    var no_bias = Gemma4AudioTensor()
    _clippable_matmul_seq_mt(
        arena.q_buf, q_w, no_bias, norm_src, n_pos, n_embd, n_embd,
        arena.x_clamped_scratch, arena.max_in_dim, n_workers,
    )
    _clippable_matmul_seq_mt(
        arena.k_buf, k_w, no_bias, norm_src, n_pos, n_embd, n_embd,
        arena.x_clamped_scratch, arena.max_in_dim, n_workers,
    )
    _clippable_matmul_seq_mt(
        arena.v_buf, v_w, no_bias, norm_src, n_pos, n_embd, n_embd,
        arena.x_clamped_scratch, arena.max_in_dim, n_workers,
    )

    # Precompute combined per-head-dim Q/K scales matching gemma4a.cpp:85-111
    var ln2 = log(Float32(2.0))
    var q_base_scale = (Float32(1.0) / sqrt(Float32(head_dim))) / ln2
    var k_base_scale = log(Float32(1.0) + exp(Float32(1.0))) / ln2
    var has_qd = per_dim_scale_w.is_present()
    var has_kd = per_dim_k_scale_w.is_present()
    for d in range(head_dim):
        var qs = q_base_scale
        if has_qd:
            qs *= _read_elem_f32(per_dim_scale_w.ptr, per_dim_scale_w.dtype, d)
        arena.q_dim_scale[unsafe_offset=d] = qs

        var ks = k_base_scale
        if has_kd:
            ks *= _read_elem_f32(per_dim_k_scale_w.ptr, per_dim_k_scale_w.dtype, d)
        arena.k_dim_scale[unsafe_offset=d] = ks

    # Scale Q and K in-place across positions
    var q_ptr = arena.q_buf
    var k_ptr = arena.k_buf
    var v_ptr = arena.v_buf
    var qd_ptr = arena.q_dim_scale
    var kd_ptr = arena.k_dim_scale

    var nw_scale = n_workers if n_pos > n_workers else n_pos
    if nw_scale < 1:
        nw_scale = 1

    def scale_worker(wid: Int) {imm}:
        var t = wid
        while t < n_pos:
            var base = t * n_embd
            for h in range(n_heads):
                var off = base + h * head_dim
                for d in range(head_dim):
                    q_ptr[unsafe_offset=off + d] *= qd_ptr[unsafe_offset=d]
                    k_ptr[unsafe_offset=off + d] *= kd_ptr[unsafe_offset=d]
            t += nw_scale

    if nw_scale == 1:
        scale_worker(0)
    else:
        parallelize(scale_worker, nw_scale, nw_scale)

    # Project [13, n_embd] RPE if present
    var has_rpe = attn_k_rel_w.is_present()
    if has_rpe:
        _clippable_matmul_seq_mt(
            arena.rpe_k_buf,
            attn_k_rel_w,
            no_bias,
            arena.pos_emb,
            GEMMA4_AUDIO_RPE_LEN,
            n_embd,
            n_embd,
            arena.x_clamped_scratch,
            arena.max_in_dim,
            n_workers,
        )

    # Chunked local causal self-attention parallelized over query positions gq
    var rpe_ptr = arena.rpe_k_buf
    var ctx_out_ptr = arena.tmp_norm
    var scores_pool = arena.attn_scores
    var probs_pool = arena.attn_probs
    var inv_softcap = Float32(1.0) / softcap

    def attn_worker(wid: Int) {imm}:
        var scores = scores_pool.unsafe_offset(wid * 16)
        var probs = probs_pool.unsafe_offset(wid * 16)
        var gq = wid
        while gq < n_pos:
            var k_start = gq - (GEMMA4_AUDIO_MAX_PAST - 1)
            if k_start < 0:
                k_start = 0
            var k_end = gq + 1
            var k_len = k_end - k_start
            var q_row = q_ptr.unsafe_offset(gq * n_embd)
            var out_row = ctx_out_ptr.unsafe_offset(gq * n_embd)

            for h in range(n_heads):
                var h_off = h * head_dim
                var q_h = q_row.unsafe_offset(h_off)
                var out_h = out_row.unsafe_offset(h_off)

                var max_score: Float32 = -1.0e30
                for ki in range(k_len):
                    var gk = k_start + ki
                    var k_h = k_ptr.unsafe_offset(gk * n_embd + h_off)
                    var dot_qk: Float32 = 0.0
                    for d in range(head_dim):
                        dot_qk += q_h[unsafe_offset=d] * k_h[unsafe_offset=d]

                    if has_rpe:
                        var r_idx = GEMMA4_AUDIO_MAX_PAST - (gq - gk)
                        var r_h = rpe_ptr.unsafe_offset(r_idx * n_embd + h_off)
                        var dot_qr: Float32 = 0.0
                        for d in range(head_dim):
                            dot_qr += q_h[unsafe_offset=d] * r_h[unsafe_offset=d]
                        dot_qk += dot_qr

                    var s = softcap * tanh(dot_qk * inv_softcap)
                    scores[unsafe_offset=ki] = s
                    if s > max_score:
                        max_score = s

                var sum_exp: Float32 = 0.0
                for ki in range(k_len):
                    var e = exp(scores[unsafe_offset=ki] - max_score)
                    probs[unsafe_offset=ki] = e
                    sum_exp += e
                var inv_sum = Float32(1.0) / sum_exp
                for ki in range(k_len):
                    probs[unsafe_offset=ki] *= inv_sum

                for d in range(head_dim):
                    out_h[unsafe_offset=d] = Float32(0.0)
                for ki in range(k_len):
                    var p_val = probs[unsafe_offset=ki]
                    var gk = k_start + ki
                    var v_h = v_ptr.unsafe_offset(gk * n_embd + h_off)
                    for d in range(head_dim):
                        out_h[unsafe_offset=d] += p_val * v_h[unsafe_offset=d]

            gq += nw_scale

    if nw_scale == 1:
        attn_worker(0)
    else:
        parallelize(attn_worker, nw_scale, nw_scale)

    _clippable_matmul_seq_mt(
        arena.tmp_out,
        o_w,
        o_b,
        arena.tmp_norm,
        n_pos,
        n_embd,
        n_embd,
        arena.x_clamped_scratch,
        arena.max_in_dim,
        n_workers,
    )
    if post_norm_w.is_present():
        _unpack_tensor_f32(post_norm_w, arena.norm_w_buf, n_embd)
        _rms_norm_seq_mt(
            arena.tmp_norm,
            arena.tmp_out,
            arena.norm_w_buf,
            True,
            n_pos,
            n_embd,
            eps,
            n_workers,
        )
        _add_scaled_residual_mt(residual, arena.tmp_norm, Float32(1.0), n_pos * n_embd, n_workers)
    else:
        _add_scaled_residual_mt(residual, arena.tmp_out, Float32(1.0), n_pos * n_embd, n_workers)


def _run_conformer_conv_module(
        residual: FloatPtr,
        mut arena: Gemma4AudioEncoderArena,
        pre_conv_norm_w: Gemma4AudioTensor,
        pw1_w: Gemma4AudioTensor,
        pw1_b: Gemma4AudioTensor,
        dw_w: Gemma4AudioTensor,
        dw_b: Gemma4AudioTensor,
        post_dw_norm_w: Gemma4AudioTensor,
        pw2_w: Gemma4AudioTensor,
        pw2_b: Gemma4AudioTensor,
        n_pos: Int,
        n_embd: Int,
        conv_k: Int,
        eps: Float32,
        n_workers: Int,
    ) raises:
    """ Execute Conformer causal depthwise convolution module with GLU gating and normalization."""
    _unpack_tensor_f32(pre_conv_norm_w, arena.norm_w_buf, n_embd)
    _rms_norm_seq_mt(
        arena.tmp_norm,
        residual,
        arena.norm_w_buf,
        True,
        n_pos,
        n_embd,
        eps,
        n_workers,
    )

    _clippable_matmul_seq_mt(
        arena.tmp_pw1,
        pw1_w,
        pw1_b,
        arena.tmp_norm,
        n_pos,
        n_embd,
        n_embd * 2,
        arena.x_clamped_scratch,
        arena.max_in_dim,
        n_workers,
    )

    var nw = n_workers if n_pos > n_workers else n_pos
    if nw < 1:
        nw = 1

    # GLU: a * sigmoid(b) across [n_pos, 2*n_embd] -> [n_pos, n_embd]
    var pw1_ptr = arena.tmp_pw1
    var glu_ptr = arena.tmp_glu
    var stride_pw1 = n_embd * 2

    def glu_worker(wid: Int) {imm}:
        var t = wid
        while t < n_pos:
            var src = pw1_ptr.unsafe_offset(t * stride_pw1)
            var dst = glu_ptr.unsafe_offset(t * n_embd)
            for d in range(n_embd):
                var a = src[unsafe_offset=d]
                var b = src[unsafe_offset=d + n_embd]
                var sig = Float32(1.0) / (Float32(1.0) + exp(-b))
                dst[unsafe_offset=d] = a * sig
            t += nw

    if nw == 1:
        glu_worker(0)
    else:
        parallelize(glu_worker, nw, nw)

    # Unpack causal depthwise Conv1D weight [conv_k, n_embd] and optional bias [n_embd]
    _unpack_tensor_f32(dw_w, arena.dw_w_buf, conv_k * n_embd)
    var has_dw_b = dw_b.is_present()
    if has_dw_b:
        _unpack_tensor_f32(dw_b, arena.dw_b_buf, n_embd)

    var dw_ptr = arena.tmp_dw
    var dw_w_ptr = arena.dw_w_buf
    var dw_b_ptr = arena.dw_b_buf
    var left_pad = conv_k - 1

    def dw_worker(wid: Int) {imm}:
        var t = wid
        while t < n_pos:
            var dst = dw_ptr.unsafe_offset(t * n_embd)
            for d in range(n_embd):
                var acc = dw_b_ptr[unsafe_offset=d] if has_dw_b else Float32(0.0)
                var w_row = dw_w_ptr.unsafe_offset(d * conv_k)
                for k in range(conv_k):
                    var src_t = t + k - left_pad
                    if src_t >= 0:
                        acc += glu_ptr[unsafe_offset=src_t * n_embd + d] * w_row[unsafe_offset=k]
                dst[unsafe_offset=d] = acc
            t += nw

    if nw == 1:
        dw_worker(0)
    else:
        parallelize(dw_worker, nw, nw)

    var silu_buf = arena.tmp_dw
    if post_dw_norm_w.is_present():
        _unpack_tensor_f32(post_dw_norm_w, arena.norm_w_buf, n_embd)
        _rms_norm_seq_mt(
            arena.tmp_norm,
            arena.tmp_dw,
            arena.norm_w_buf,
            True,
            n_pos,
            n_embd,
            eps,
            n_workers,
        )
        silu_buf = arena.tmp_norm

    _silu_inplace_mt(silu_buf, n_pos * n_embd, n_workers)

    _clippable_matmul_seq_mt(
        arena.tmp_out,
        pw2_w,
        pw2_b,
        silu_buf,
        n_pos,
        n_embd,
        n_embd,
        arena.x_clamped_scratch,
        arena.max_in_dim,
        n_workers,
    )
    _add_scaled_residual_mt(residual, arena.tmp_out, Float32(1.0), n_pos * n_embd, n_workers)


# ─── Public End-to-End Conformer Encoder Entry Points ────────────────────────

def gemma4_audio_encode_with_arena(
        mm: Gemma4AudioMmproj,
        mel: Gemma4AudioMel,
        mut arena: Gemma4AudioEncoderArena,
        mut out_emb: Gemma4AudioEmbeddings,
        n_threads: Int = 0,
    ) raises -> Bool:
    """ Encode a single `Gemma4AudioMel` chunk using a pre-allocated reusable `Gemma4AudioEncoderArena`."""
    if mel.n_mel <= 0 or mel.n_len <= 0 or Int(mel.data) == 0:
        return False

    var n_mel = mel.n_mel
    var n_frames = mel.n_len
    var n_pos = gemma4_audio_n_tokens_for_frames(n_frames)
    if n_pos <= 0:
        return False

    var nw = n_threads if n_threads > 0 else num_performance_cores()
    if nw < 1:
        nw = 1

    arena.ensure_capacity(mm, n_mel, n_frames, n_pos, nw)

    var n_embd = mm.config.n_embd
    var n_ff = mm.config.n_ff
    var n_layers = mm.config.n_layers
    var n_heads = mm.config.n_heads
    var head_dim = mm.config.head_dim
    var eps = mm.config.norm_eps
    var softcap = mm.config.attn_logit_cap
    var res_weight = mm.config.residual_weight
    var conv_k = mm.config.conv_kernel_size if mm.config.conv_kernel_size > 0 else 5

    # 1. Transpose input mel [n_mel, n_frames] -> [1, n_frames, n_mel] (t major, f inner)
    var mel_ptr = mel.data
    var in_ptr = arena.sscp_in
    var nw_t = nw if n_frames > nw else n_frames
    if nw_t < 1:
        nw_t = 1

    def transpose_in_worker(wid: Int) {imm}:
        var t = wid
        while t < n_frames:
            var dst_row = in_ptr.unsafe_offset(t * n_mel)
            for m in range(n_mel):
                dst_row[unsafe_offset=m] = mel_ptr[unsafe_offset=m * n_frames + t]
            t += nw_t

    if nw_t == 1:
        transpose_in_worker(0)
    else:
        parallelize(transpose_in_worker, nw_t, nw_t)

    # 2. Subsampling Conv2D Block 0 -> Channel LayerNorm -> ReLU
    var c0 = mm.sscp_conv_w0.ne3
    var h1 = (n_frames - 1) // 2 + 1
    var w1 = (n_mel - 1) // 2 + 1
    _unpack_tensor_f32(mm.sscp_conv_w0, arena.conv_w_buf, 9 * 1 * c0)
    if mm.sscp_conv_b0.is_present():
        _unpack_tensor_f32(mm.sscp_conv_b0, arena.conv_b_buf, c0)
    if mm.sscp_norm_w0.is_present():
        _unpack_tensor_f32(mm.sscp_norm_w0, arena.conv_norm_buf, c0)

    _conv2d_stride2_pad1_relu_norm_mt(
        arena.sscp_c0,
        arena.sscp_in,
        arena.conv_w_buf,
        arena.conv_b_buf,
        mm.sscp_conv_b0.is_present(),
        arena.conv_norm_buf,
        mm.sscp_norm_w0.is_present(),
        1,
        n_frames,
        n_mel,
        c0,
        eps,
        nw,
    )

    # 3. Subsampling Conv2D Block 1 -> Channel LayerNorm -> ReLU
    var c1 = mm.sscp_conv_w1.ne3
    var h2 = (h1 - 1) // 2 + 1
    var w2 = (w1 - 1) // 2 + 1
    _unpack_tensor_f32(mm.sscp_conv_w1, arena.conv_w_buf, 9 * c0 * c1)
    if mm.sscp_conv_b1.is_present():
        _unpack_tensor_f32(mm.sscp_conv_b1, arena.conv_b_buf, c1)
    if mm.sscp_norm_w1.is_present():
        _unpack_tensor_f32(mm.sscp_norm_w1, arena.conv_norm_buf, c1)

    _conv2d_stride2_pad1_relu_norm_mt(
        arena.sscp_c1,
        arena.sscp_c0,
        arena.conv_w_buf,
        arena.conv_b_buf,
        mm.sscp_conv_b1.is_present(),
        arena.conv_norm_buf,
        mm.sscp_norm_w1.is_present(),
        c0,
        h1,
        w1,
        c1,
        eps,
        nw,
    )

    # 4. Flatten [c1, h2, w2] -> [n_pos, w2 * c1] (f outer, c inner matching gemma4a.cpp:36-37)
    var flat_dim = w2 * c1
    var hw2 = h2 * w2
    var c1_ptr = arena.sscp_c1
    var flat_ptr = arena.sscp_flat
    var nw_p = nw if n_pos > nw else n_pos
    if nw_p < 1:
        nw_p = 1

    def flatten_worker(wid: Int) {imm}:
        var t = wid
        while t < n_pos:
            var dst = flat_ptr.unsafe_offset(t * flat_dim)
            var t_off = t * w2
            for f in range(w2):
                var f_off = f * c1
                for c in range(c1):
                    dst[unsafe_offset=f_off + c] = c1_ptr[unsafe_offset=c * hw2 + t_off + f]
            t += nw_p

    if nw_p == 1:
        flatten_worker(0)
    else:
        parallelize(flatten_worker, nw_p, nw_p)

    # 5. Subsampling input projection [n_pos, flat_dim] -> [n_pos, n_embd]
    _clippable_matmul_seq_mt(
        arena.cur,
        mm.sscp_inp_proj_w,
        mm.sscp_inp_proj_b,
        arena.sscp_flat,
        n_pos,
        flat_dim,
        n_embd,
        arena.x_clamped_scratch,
        arena.max_in_dim,
        nw,
    )

    # 6. Conformer Blocks
    for il in range(n_layers):
        # FFN 1 (half-step)
        if (
            mm.layers[il].ff_norm_w.is_present()
            and mm.layers[il].ff_up_w.is_present()
            and mm.layers[il].ff_down_w.is_present()
        ):
            _run_conformer_ffn(
                arena.cur,
                arena,
                mm.layers[il].ff_norm_w,
                mm.layers[il].ff_up_w,
                mm.layers[il].ff_up_b,
                mm.layers[il].ff_down_w,
                mm.layers[il].ff_down_b,
                mm.layers[il].ff_post_norm_w,
                n_pos,
                n_embd,
                n_ff,
                eps,
                res_weight,
                nw,
            )

        # Chunked local causal self-attention with RPE
        if (
            mm.layers[il].q_w.is_present()
            and mm.layers[il].k_w.is_present()
            and mm.layers[il].v_w.is_present()
            and mm.layers[il].o_w.is_present()
        ):
            _run_conformer_attn(
                arena.cur,
                arena,
                mm.layers[il].attn_pre_norm_w,
                mm.layers[il].q_w,
                mm.layers[il].k_w,
                mm.layers[il].v_w,
                mm.layers[il].per_dim_scale_w,
                mm.layers[il].per_dim_k_scale_w,
                mm.layers[il].attn_k_rel_w,
                mm.layers[il].o_w,
                mm.layers[il].o_b,
                mm.layers[il].attn_post_norm_w,
                n_pos,
                n_embd,
                n_heads,
                head_dim,
                eps,
                softcap,
                nw,
            )

        # Causal depthwise convolution module
        if (
            mm.layers[il].norm_conv_w.is_present()
            and mm.layers[il].conv_pw1_w.is_present()
            and mm.layers[il].conv_dw_w.is_present()
            and mm.layers[il].conv_pw2_w.is_present()
        ):
            _run_conformer_conv_module(
                arena.cur,
                arena,
                mm.layers[il].norm_conv_w,
                mm.layers[il].conv_pw1_w,
                mm.layers[il].conv_pw1_b,
                mm.layers[il].conv_dw_w,
                mm.layers[il].conv_dw_b,
                mm.layers[il].conv_norm_w,
                mm.layers[il].conv_pw2_w,
                mm.layers[il].conv_pw2_b,
                n_pos,
                n_embd,
                conv_k,
                eps,
                nw,
            )

        # FFN 2 (half-step)
        if (
            mm.layers[il].ff_norm_1_w.is_present()
            and mm.layers[il].ff_up_1_w.is_present()
            and mm.layers[il].ff_down_1_w.is_present()
        ):
            _run_conformer_ffn(
                arena.cur,
                arena,
                mm.layers[il].ff_norm_1_w,
                mm.layers[il].ff_up_1_w,
                mm.layers[il].ff_up_1_b,
                mm.layers[il].ff_down_1_w,
                mm.layers[il].ff_down_1_b,
                mm.layers[il].ff_post_norm_1_w,
                n_pos,
                n_embd,
                n_ff,
                eps,
                res_weight,
                nw,
            )

        # Block output norm (in-place per token row)
        if mm.layers[il].ln_2_w.is_present():
            _unpack_tensor_f32(mm.layers[il].ln_2_w, arena.norm_w_buf, n_embd)
            _rms_norm_seq_mt(
                arena.cur,
                arena.cur,
                arena.norm_w_buf,
                True,
                n_pos,
                n_embd,
                eps,
                nw,
            )

    # 7. Audio Output Projection
    var proj_in = arena.cur
    var mid_dim = n_embd
    if mm.audio_out_proj_w.is_present():
        mid_dim = mm.audio_out_proj_w.ne1
        _clippable_matmul_seq_mt(
            arena.cur_proj,
            mm.audio_out_proj_w,
            mm.audio_out_proj_b,
            arena.cur,
            n_pos,
            n_embd,
            mid_dim,
            arena.x_clamped_scratch,
            arena.max_in_dim,
            nw,
        )
        proj_in = arena.cur_proj

    # 8. Audio Multimodal Embedder: RMSNorm -> soft_emb_norm -> mm_input_proj
    if proj_in == arena.cur:
        unsafe_memcpy(dest=arena.cur_proj, src=arena.cur, count=n_pos * mid_dim)
        proj_in = arena.cur_proj

    if mm.mm_soft_emb_norm_w.is_present():
        _unpack_tensor_f32(mm.mm_soft_emb_norm_w, arena.norm_w_buf, mid_dim)
        _rms_norm_seq_mt(
            proj_in,
            proj_in,
            arena.norm_w_buf,
            True,
            n_pos,
            mid_dim,
            eps,
            nw,
        )
    else:
        _rms_norm_seq_mt(
            proj_in,
            proj_in,
            arena.norm_w_buf,
            False,
            n_pos,
            mid_dim,
            eps,
            nw,
        )

    var out_dim = mm.mm_input_proj_w.ne1 if mm.mm_input_proj_w.is_present() and mm.mm_input_proj_w.ne1 > 0 else mid_dim
    out_emb.resize(n_pos, out_dim)

    if mm.mm_input_proj_w.is_present():
        var no_bias = Gemma4AudioTensor()
        _clippable_matmul_seq_mt(
            out_emb.data,
            mm.mm_input_proj_w,
            no_bias,
            proj_in,
            n_pos,
            mid_dim,
            out_dim,
            arena.x_clamped_scratch,
            arena.max_in_dim,
            nw,
        )
    else:
        unsafe_memcpy(dest=out_emb.data, src=proj_in, count=n_pos * out_dim)

    return True


def gemma4_audio_encode(
        mm: Gemma4AudioMmproj,
        mel: Gemma4AudioMel,
        mut out_emb: Gemma4AudioEmbeddings,
        n_threads: Int = 0,
    ) raises -> Bool:
    """ Encode a single `Gemma4AudioMel` chunk using a temporary `Gemma4AudioEncoderArena`."""
    var arena = Gemma4AudioEncoderArena()
    try:
        var ok = gemma4_audio_encode_with_arena(mm, mel, arena, out_emb, n_threads)
        arena.free()
        return ok
    except e:
        arena.free()
        raise e^

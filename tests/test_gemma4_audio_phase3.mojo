""" Unit & reference-parity tests for Gemma 4 Audio Phase 3 USM Conformer Encoder
(`src/llamojo/gemma4_audio/conformer.mojo`).

Tests:
1. `gemma4_clippable_matmul`: verifies input clamping, output clamping, and post-clamp bias addition.
2. `gemma4_sinusoidal_rpe`: verifies exact `[13, n_embd]` sinusoidal RPE entries (`pos=12..0`).
3. End-to-end `gemma4_audio_encode` on a deterministic synthetic `gemma4a` `mmproj` GGUF
   (`n_mel=8, n_frames=17 -> n_pos=5, proj_dim=24`) with active `ClippableLinear` bounds,
   verifying output shape, finiteness, determinism, and numerical parity (`atol=1e-4`)
   against an independent Python reference implementation of `gemma4a.cpp`.
"""

from std.collections import List
from std.ffi import external_call
from std.math import sin, cos, isnan, isinf
from std.memory import Pointer, bitcast
from std.memory.alloc import unsafe_alloc
from std.testing import assert_true, assert_equal, assert_almost_equal

from llamojo import (
    GGUF_MAGIC,
    GGUF_VERSION,
    GGUF_DEFAULT_ALIGNMENT,
    GGUFValueType,
    GGMLType,
    ggml_type_size_in_bytes,
    Gemma4AudioMel,
    Gemma4AudioTensor,
    Gemma4AudioEmbeddings,
    gemma4_audio_load_mmproj,
    gemma4_clippable_matmul,
    gemma4_sinusoidal_rpe,
    gemma4_audio_encode,
)
from llamojo.gguf import align_offset

comptime FloatPtr = Pointer[Float32, MutUntrackedOrigin]


@always_inline
def _w_u32(mut buf: List[UInt8], v: UInt32):
    buf.append(UInt8(v & 0xFF))
    buf.append(UInt8((v >> 8) & 0xFF))
    buf.append(UInt8((v >> 16) & 0xFF))
    buf.append(UInt8((v >> 24) & 0xFF))


@always_inline
def _w_u64(mut buf: List[UInt8], v: UInt64):
    _w_u32(buf, UInt32(v & 0xFFFFFFFF))
    _w_u32(buf, UInt32((v >> 32) & 0xFFFFFFFF))


@always_inline
def _w_f32(mut buf: List[UInt8], v: Float32):
    _w_u32(buf, bitcast[DType.uint32](v))


@always_inline
def _w_str(mut buf: List[UInt8], s: String):
    var blen = s.byte_length()
    _w_u64(buf, UInt64(blen))
    var p = s.unsafe_ptr()
    for i in range(blen):
        buf.append(p[unsafe_offset=i])


def _unlink_file(path: String):
    var n = path.byte_length()
    var c = path.unsafe_ptr()
    var buf = List[UInt8]()
    buf.reserve(n + 1)
    for i in range(n):
        buf.append(c[unsafe_offset=i])
    buf.append(UInt8(0))
    _ = external_call["unlink", Int32](buf.unsafe_ptr())


struct _SynF32Tensor(Copyable, Movable):
    var name: String
    var dims: List[UInt64]
    var seed: Int
    var scale: Float32
    var const_mode: Bool
    var const_val: Float32
    var offset: UInt64
    var n_elems: Int
    var n_bytes: UInt64

    def __init__(
        out self,
        name: String,
        var dims: List[UInt64],
        seed: Int = 1,
        scale: Float32 = 0.05,
        const_mode: Bool = False,
        const_val: Float32 = 0.0,
    ):
        self.name = name
        var ne: UInt64 = 1
        for i in range(len(dims)):
            ne *= dims[i]
        self.dims = dims^
        self.seed = seed
        self.scale = scale
        self.const_mode = const_mode
        self.const_val = const_val
        self.offset = 0
        self.n_elems = Int(ne)
        self.n_bytes = ggml_type_size_in_bytes(GGMLType.F32, ne)


def _d1(a: Int) -> List[UInt64]:
    var d = List[UInt64]()
    d.append(UInt64(a))
    return d^


def _d2(a: Int, b: Int) -> List[UInt64]:
    var d = List[UInt64]()
    d.append(UInt64(a))
    d.append(UInt64(b))
    return d^


def _d4(a: Int, b: Int, c: Int, d0: Int) -> List[UInt64]:
    var d = List[UInt64]()
    d.append(UInt64(a))
    d.append(UInt64(b))
    d.append(UInt64(c))
    d.append(UInt64(d0))
    return d^


def _det_weight(seed: Int, idx: Int, scale: Float32) -> Float32:
    var v = ((seed * 31 + idx * 17 + 7) % 23) - 11
    return Float32(v) * scale


def _write_conformer_test_gguf(path: String) raises:
    var n_embd = 16
    var n_ff = 32
    var n_layers = 2
    var n_heads = 2
    var n_mel = 8
    var proj_dim = 24
    # Conv2D: 8 -> 4 -> 2 freq bins, channels 1 -> 4 -> 4 -> flat_dim = 4 * 2 = 8
    var oc0 = 4
    var oc1 = 4
    var flat_dim = oc1 * 2

    var tensors = List[_SynF32Tensor]()
    tensors.append(_SynF32Tensor("a.conv1d.0.weight", _d4(3, 3, 1, oc0), 1, 0.05))
    tensors.append(_SynF32Tensor("a.conv1d.0.bias", _d1(oc0), 2, 0.02))
    tensors.append(_SynF32Tensor("a.conv1d.0.norm.weight", _d1(oc0), 3, 0.0, True, 1.0))
    tensors.append(_SynF32Tensor("a.conv1d.1.weight", _d4(3, 3, oc0, oc1), 4, 0.05))
    tensors.append(_SynF32Tensor("a.conv1d.1.bias", _d1(oc1), 5, 0.02))
    tensors.append(_SynF32Tensor("a.conv1d.1.norm.weight", _d1(oc1), 6, 0.0, True, 1.0))
    tensors.append(_SynF32Tensor("a.input_projection.weight", _d2(flat_dim, n_embd), 7, 0.05))
    tensors.append(_SynF32Tensor("a.input_projection.bias", _d1(n_embd), 8, 0.01))
    tensors.append(_SynF32Tensor("a.input_projection.input_min", _d1(1), 0, 0.0, True, -3.0))
    tensors.append(_SynF32Tensor("a.input_projection.input_max", _d1(1), 0, 0.0, True, 3.0))
    tensors.append(_SynF32Tensor("a.input_projection.output_min", _d1(1), 0, 0.0, True, -4.0))
    tensors.append(_SynF32Tensor("a.input_projection.output_max", _d1(1), 0, 0.0, True, 4.0))

    for il in range(n_layers):
        var p = "a.blk." + String(il) + "."
        var s0 = 20 + il * 30
        tensors.append(_SynF32Tensor(p + "ffn_norm.weight", _d1(n_embd), s0 + 1, 0.0, True, 1.0))
        tensors.append(_SynF32Tensor(p + "ffn_up.weight", _d2(n_embd, n_ff), s0 + 2, 0.04))
        tensors.append(_SynF32Tensor(p + "ffn_down.weight", _d2(n_ff, n_embd), s0 + 3, 0.04))
        tensors.append(_SynF32Tensor(p + "ffn_post_norm.weight", _d1(n_embd), s0 + 4, 0.0, True, 1.0))

        tensors.append(_SynF32Tensor(p + "attn_pre_norm.weight", _d1(n_embd), s0 + 5, 0.0, True, 1.0))
        tensors.append(_SynF32Tensor(p + "attn_q.weight", _d2(n_embd, n_embd), s0 + 6, 0.04))
        tensors.append(_SynF32Tensor(p + "attn_k.weight", _d2(n_embd, n_embd), s0 + 7, 0.04))
        tensors.append(_SynF32Tensor(p + "attn_v.weight", _d2(n_embd, n_embd), s0 + 8, 0.04))
        tensors.append(_SynF32Tensor(p + "per_dim_scale.weight", _d1(n_embd // n_heads), s0 + 9, 0.0, True, 1.0))
        tensors.append(_SynF32Tensor(p + "per_dim_k_scale.weight", _d1(n_embd // n_heads), s0 + 10, 0.0, True, 1.0))
        tensors.append(_SynF32Tensor(p + "attn_k_rel.weight", _d2(n_embd, n_embd), s0 + 11, 0.03))
        tensors.append(_SynF32Tensor(p + "attn_out.weight", _d2(n_embd, n_embd), s0 + 12, 0.04))
        tensors.append(_SynF32Tensor(p + "attn_post_norm.weight", _d1(n_embd), s0 + 13, 0.0, True, 1.0))

        tensors.append(_SynF32Tensor(p + "conv_norm.weight", _d1(n_embd), s0 + 14, 0.0, True, 1.0))
        tensors.append(_SynF32Tensor(p + "conv_pw1.weight", _d2(n_embd, n_embd * 2), s0 + 15, 0.04))
        tensors.append(_SynF32Tensor(p + "conv_dw.weight", _d2(5, n_embd), s0 + 16, 0.05))
        tensors.append(_SynF32Tensor(p + "norm_conv.weight", _d1(n_embd), s0 + 17, 0.0, True, 1.0))
        tensors.append(_SynF32Tensor(p + "conv_pw2.weight", _d2(n_embd, n_embd), s0 + 18, 0.04))

        tensors.append(_SynF32Tensor(p + "ffn_norm_1.weight", _d1(n_embd), s0 + 19, 0.0, True, 1.0))
        tensors.append(_SynF32Tensor(p + "ffn_up_1.weight", _d2(n_embd, n_ff), s0 + 20, 0.04))
        tensors.append(_SynF32Tensor(p + "ffn_down_1.weight", _d2(n_ff, n_embd), s0 + 21, 0.04))
        tensors.append(_SynF32Tensor(p + "ffn_post_norm_1.weight", _d1(n_embd), s0 + 22, 0.0, True, 1.0))
        tensors.append(_SynF32Tensor(p + "ln2.weight", _d1(n_embd), s0 + 23, 0.0, True, 1.0))

    tensors.append(_SynF32Tensor("a.pre_encode.out.weight", _d2(n_embd, proj_dim), 90, 0.04))
    tensors.append(_SynF32Tensor("a.pre_encode.out.bias", _d1(proj_dim), 91, 0.01))
    tensors.append(_SynF32Tensor("mm.a.soft_emb_norm.weight", _d1(proj_dim), 92, 0.0, True, 1.0))
    tensors.append(_SynF32Tensor("mm.a.input_projection.weight", _d2(proj_dim, proj_dim), 93, 0.04))

    var cur_off: UInt64 = 0
    for i in range(len(tensors)):
        tensors[i].offset = cur_off
        cur_off = align_offset(cur_off + tensors[i].n_bytes, GGUF_DEFAULT_ALIGNMENT)

    var buf = List[UInt8]()
    _w_u32(buf, GGUF_MAGIC)
    _w_u32(buf, GGUF_VERSION)
    _w_u64(buf, UInt64(len(tensors)))
    _w_u64(buf, UInt64(7))

    _w_str(buf, "clip.has_audio_encoder")
    _w_u32(buf, GGUFValueType.BOOL)
    buf.append(UInt8(1))

    _w_str(buf, "clip.audio.projector_type")
    _w_u32(buf, GGUFValueType.STRING)
    _w_str(buf, "gemma4a")

    _w_str(buf, "clip.audio.embedding_length")
    _w_u32(buf, GGUFValueType.UINT32)
    _w_u32(buf, UInt32(n_embd))

    _w_str(buf, "clip.audio.feed_forward_length")
    _w_u32(buf, GGUFValueType.UINT32)
    _w_u32(buf, UInt32(n_ff))

    _w_str(buf, "clip.audio.block_count")
    _w_u32(buf, GGUFValueType.UINT32)
    _w_u32(buf, UInt32(n_layers))

    _w_str(buf, "clip.audio.attention.head_count")
    _w_u32(buf, GGUFValueType.UINT32)
    _w_u32(buf, UInt32(n_heads))

    _w_str(buf, "clip.audio.num_mel_bins")
    _w_u32(buf, GGUFValueType.UINT32)
    _w_u32(buf, UInt32(n_mel))

    for i in range(len(tensors)):
        _w_str(buf, tensors[i].name)
        _w_u32(buf, UInt32(len(tensors[i].dims)))
        for d in range(len(tensors[i].dims)):
            _w_u64(buf, tensors[i].dims[d])
        _w_u32(buf, GGMLType.F32)
        _w_u64(buf, tensors[i].offset)

    var data_start = align_offset(UInt64(len(buf)), GGUF_DEFAULT_ALIGNMENT)
    while UInt64(len(buf)) < data_start:
        buf.append(UInt8(0))

    for i in range(len(tensors)):
        var target_off = data_start + tensors[i].offset
        while UInt64(len(buf)) < target_off:
            buf.append(UInt8(0))
        if tensors[i].const_mode:
            for _ in range(tensors[i].n_elems):
                _w_f32(buf, tensors[i].const_val)
        else:
            for k in range(tensors[i].n_elems):
                _w_f32(buf, _det_weight(tensors[i].seed, k, tensors[i].scale))

    with open(path, "w") as f:
        f.write_bytes(buf)


def test_clippable_matmul() raises:
    print("Testing gemma4_clippable_matmul (input clamp, output clamp, post-clamp bias)...")
    # W: [in=3, out=2] = [[2, 2, 2], [-3, 1, 0]]
    var w_buf = unsafe_alloc[Float32](6)
    w_buf[unsafe_offset=0] = 2.0
    w_buf[unsafe_offset=1] = 2.0
    w_buf[unsafe_offset=2] = 2.0
    w_buf[unsafe_offset=3] = -3.0
    w_buf[unsafe_offset=4] = 1.0
    w_buf[unsafe_offset=5] = 0.0

    var b_buf = unsafe_alloc[Float32](2)
    b_buf[unsafe_offset=0] = 0.5
    b_buf[unsafe_offset=1] = -0.25

    var w = Gemma4AudioTensor()
    w.ptr = w_buf.unsafe_bitcast[UInt8]()
    w.dtype = GGMLType.F32
    w.ne0 = 3
    w.ne1 = 2
    w.n_dims = 2
    w.clamp.inp_min = -2.0
    w.clamp.inp_max = 2.0
    w.clamp.out_min = -5.0
    w.clamp.out_max = 5.0
    w.clamp.has_inp_clamp = True
    w.clamp.has_out_clamp = True

    var b = Gemma4AudioTensor()
    b.ptr = b_buf.unsafe_bitcast[UInt8]()
    b.dtype = GGMLType.F32
    b.ne0 = 2
    b.n_dims = 1

    # x = [10.0, 1.0, -5.0] -> clamped to [2.0, 1.0, -2.0]
    # row 0: 2*2 + 2*1 + 2*(-2) = 2.0 -> clamp[-5,5] = 2.0 -> +0.5 = 2.5
    # row 1: -3*2 + 1*1 + 0 = -5.0 -> clamp[-5,5] = -5.0 -> -0.25 = -5.25
    var x = unsafe_alloc[Float32](3)
    x[unsafe_offset=0] = 10.0
    x[unsafe_offset=1] = 1.0
    x[unsafe_offset=2] = -5.0

    var out = unsafe_alloc[Float32](2)
    var s1 = unsafe_alloc[Float32](4)

    gemma4_clippable_matmul(out, w, b, x, s1)
    assert_almost_equal(out[unsafe_offset=0], Float32(2.5), atol=1e-6)
    assert_almost_equal(out[unsafe_offset=1], Float32(-5.25), atol=1e-6)

    w_buf.unsafe_free()
    b_buf.unsafe_free()
    x.unsafe_free()
    out.unsafe_free()
    s1.unsafe_free()
    print("  ✓ gemma4_clippable_matmul verified")


def test_sinusoidal_rpe() raises:
    print("Testing gemma4_sinusoidal_rpe ([13, 16] positions 12..0)...")
    var n_embd = 16
    var pos_emb = unsafe_alloc[Float32](13 * n_embd)
    gemma4_sinusoidal_rpe(pos_emb, n_embd, 12)

    # Row 12 -> position = 0 -> sin(0) = 0, cos(0) = 1
    for i in range(8):
        assert_almost_equal(pos_emb[unsafe_offset=12 * n_embd + i], Float32(0.0), atol=1e-6)
        assert_almost_equal(pos_emb[unsafe_offset=12 * n_embd + i + 8], Float32(1.0), atol=1e-6)

    # Row 0 -> position = 12, i = 0 -> inv_ts = 1.0 -> sin(12), cos(12)
    assert_almost_equal(pos_emb[unsafe_offset=0], Float32(sin(Float64(12.0))), atol=1e-6)
    assert_almost_equal(pos_emb[unsafe_offset=8], Float32(cos(Float64(12.0))), atol=1e-6)

    pos_emb.unsafe_free()
    print("  ✓ gemma4_sinusoidal_rpe verified")


def test_conformer_end_to_end() raises:
    print("Testing end-to-end gemma4_audio_encode (Conv2D -> 2x Conformer -> MM Embedder)...")
    var path = String("tests/.tmp_gemma4a_conformer.gguf")
    _write_conformer_test_gguf(path)

    var mm = gemma4_audio_load_mmproj(path, use_mmap=True)

    # Synthetic mel [n_mel=8, n_frames=17] -> n_pos = 5
    var mel = Gemma4AudioMel()
    mel.resize(8, 17)
    for m in range(8):
        for t in range(17):
            mel.data[unsafe_offset=m * 17 + t] = Float32(sin(Float64(m * 17 + t) * 0.25))

    var emb1 = Gemma4AudioEmbeddings()
    var emb2 = Gemma4AudioEmbeddings()
    assert_true(gemma4_audio_encode(mm, mel, emb1))
    assert_true(gemma4_audio_encode(mm, mel, emb2))

    assert_equal(emb1.n_tokens, 5)
    assert_equal(emb1.dim, 24)

    var abs_sum: Float32 = 0.0
    for i in range(emb1.n_tokens * emb1.dim):
        var v1 = emb1.data[unsafe_offset=i]
        var v2 = emb2.data[unsafe_offset=i]
        assert_true(not isnan(v1) and not isinf(v1))
        assert_almost_equal(v1, v2, atol=1e-6)
        abs_sum += v1 if v1 >= 0.0 else -v1

    assert_true(abs_sum > 0.1)
    # Cross-check against independent Python reference implementation of gemma4a.cpp
    assert_almost_equal(emb1.data[unsafe_offset=0], Float32(-1.7384786), atol=1e-4)
    assert_almost_equal(emb1.data[unsafe_offset=4 * 24 + 23], Float32(-1.7643802), atol=1e-4)
    print(
        "  ✓ End-to-end Conformer output [",
        emb1.n_tokens,
        "x",
        emb1.dim,
        "] finite & deterministic; sample[0,0]=",
        emb1.data[unsafe_offset=0],
        ", sample[4,23]=",
        emb1.data[unsafe_offset=4 * 24 + 23],
    )

    emb1.free()
    emb2.free()
    mel.free()
    mm.free()
    _unlink_file(path)


def main() raises:
    print("============================================================")
    print("Gemma 4 Audio Phase 3 Conformer Encoder Tests")
    print("============================================================")
    test_clippable_matmul()
    test_sinusoidal_rpe()
    test_conformer_end_to_end()
    print("All Gemma 4 Audio Phase 3 tests passed! ✓")

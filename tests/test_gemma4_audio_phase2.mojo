""" Unit tests for Gemma 4 Audio Phase 2 (`mmproj` GGUF Loader & `ClippableLinear` Clamp Registry).

Tests:
1. Mixed-modality `gemma4a` metadata parsing (`clip.audio.projector_type`, dims, hardcoded `norm_eps = 1e-6`).
2. Complete tensor binding across subsampling Conv2D, 2-layer Conformer, output projection, and `mm.a.*`.
3. Upstream swapped `conv_norm` (pre-conv) vs `norm_conv` (post-depthwise) mapping verification.
4. `ClippableLinear` `.input_min`/`.input_max`/`.output_min`/`.output_max` parsing (F32 & F16 scalars).
5. Negative validation: non-`gemma4a` projector types raise an error.
"""

from std.collections import List
from std.ffi import external_call
from std.memory import bitcast
from std.testing import assert_true, assert_equal, assert_almost_equal

from llamojo import (
    GGUF_MAGIC,
    GGUF_VERSION,
    GGUF_DEFAULT_ALIGNMENT,
    GGUFValueType,
    GGMLType,
    ggml_type_size_in_bytes,
    GEMMA4_AUDIO_FLT_MAX,
    GEMMA4_AUDIO_NORM_EPS,
    Gemma4AudioMmproj,
    gemma4_audio_load_mmproj,
)
from llamojo.gguf import align_offset


@always_inline
def _w_u16(mut buf: List[UInt8], v: UInt16):
    buf.append(UInt8(v & 0xFF))
    buf.append(UInt8((v >> 8) & 0xFF))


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


struct _SynTensor(Copyable, Movable):
    var name: String
    var dims: List[UInt64]
    var dtype: UInt32
    var fill_f32: Float32
    var fill_u16: UInt16
    var offset: UInt64
    var n_bytes: UInt64

    def __init__(
        out self,
        name: String,
        var dims: List[UInt64],
        dtype: UInt32 = GGMLType.F32,
        fill_f32: Float32 = 0.0,
        fill_u16: UInt16 = 0,
    ):
        self.name = name
        var ne: UInt64 = 1
        for i in range(len(dims)):
            ne *= dims[i]
        self.dims = dims^
        self.dtype = dtype
        self.fill_f32 = fill_f32
        self.fill_u16 = fill_u16
        self.offset = 0
        self.n_bytes = ggml_type_size_in_bytes(dtype, ne)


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


def _write_synthetic_gemma4a_mmproj(
        path: String,
        proj_type: String = "gemma4a",
    ) raises:
    var n_embd = 16
    var n_ff = 32
    var n_layers = 2
    var n_heads = 2
    var n_mel = 128
    var proj_dim = 24

    var tensors = List[_SynTensor]()

    # Subsampling
    tensors.append(_SynTensor("a.conv1d.0.weight", _d4(3, 3, 1, 8)))
    tensors.append(_SynTensor("a.conv1d.0.bias", _d1(8)))
    tensors.append(_SynTensor("a.conv1d.0.norm.weight", _d1(8), GGMLType.F32, 1.0))
    tensors.append(_SynTensor("a.conv1d.1.weight", _d4(3, 3, 8, 4)))
    tensors.append(_SynTensor("a.conv1d.1.bias", _d1(4)))
    tensors.append(_SynTensor("a.conv1d.1.norm.weight", _d1(4), GGMLType.F32, 1.0))
    tensors.append(_SynTensor("a.input_projection.weight", _d2(n_embd, n_embd)))
    tensors.append(_SynTensor("a.input_projection.bias", _d1(n_embd)))

    # ClippableLinear bounds on a.input_projection (F32)
    tensors.append(_SynTensor("a.input_projection.input_min", _d1(1), GGMLType.F32, -6.0))
    tensors.append(_SynTensor("a.input_projection.input_max", _d1(1), GGMLType.F32, 6.0))
    tensors.append(_SynTensor("a.input_projection.output_min", _d1(1), GGMLType.F32, -12.0))
    tensors.append(_SynTensor("a.input_projection.output_max", _d1(1), GGMLType.F32, 12.0))

    # Conformer layers
    for il in range(n_layers):
        var p = "a.blk." + String(il) + "."
        tensors.append(_SynTensor(p + "ffn_norm.weight", _d1(n_embd)))
        tensors.append(_SynTensor(p + "ffn_up.weight", _d2(n_embd, n_ff)))
        tensors.append(_SynTensor(p + "ffn_up.bias", _d1(n_ff)))
        tensors.append(_SynTensor(p + "ffn_down.weight", _d2(n_ff, n_embd)))
        tensors.append(_SynTensor(p + "ffn_down.bias", _d1(n_embd)))
        tensors.append(_SynTensor(p + "ffn_post_norm.weight", _d1(n_embd)))

        tensors.append(_SynTensor(p + "attn_pre_norm.weight", _d1(n_embd)))
        tensors.append(_SynTensor(p + "attn_q.weight", _d2(n_embd, n_embd)))
        tensors.append(_SynTensor(p + "attn_k.weight", _d2(n_embd, n_embd)))
        tensors.append(_SynTensor(p + "attn_v.weight", _d2(n_embd, n_embd)))
        tensors.append(_SynTensor(p + "per_dim_scale.weight", _d1(n_embd // n_heads)))
        tensors.append(_SynTensor(p + "per_dim_k_scale.weight", _d1(n_embd // n_heads)))
        tensors.append(_SynTensor(p + "attn_k_rel.weight", _d2(n_embd, n_embd)))
        tensors.append(_SynTensor(p + "attn_out.weight", _d2(n_embd, n_embd)))
        tensors.append(_SynTensor(p + "attn_out.bias", _d1(n_embd)))
        tensors.append(_SynTensor(p + "attn_post_norm.weight", _d1(n_embd)))

        # Distinct sentinel values to verify swapped conv_norm / norm_conv loading
        var pre_conv_val = Float32(1.25) if il == 0 else Float32(1.5)
        var post_dw_val = Float32(2.75) if il == 0 else Float32(2.5)
        tensors.append(_SynTensor(p + "conv_norm.weight", _d1(n_embd), GGMLType.F32, pre_conv_val))
        tensors.append(_SynTensor(p + "conv_pw1.weight", _d2(n_embd, n_embd * 2)))
        tensors.append(_SynTensor(p + "conv_dw.weight", _d2(5, n_embd)))
        tensors.append(_SynTensor(p + "norm_conv.weight", _d1(n_embd), GGMLType.F32, post_dw_val))
        tensors.append(_SynTensor(p + "conv_pw2.weight", _d2(n_embd, n_embd)))

        tensors.append(_SynTensor(p + "ffn_norm_1.weight", _d1(n_embd)))
        tensors.append(_SynTensor(p + "ffn_up_1.weight", _d2(n_embd, n_ff)))
        tensors.append(_SynTensor(p + "ffn_down_1.weight", _d2(n_ff, n_embd)))
        tensors.append(_SynTensor(p + "ffn_post_norm_1.weight", _d1(n_embd)))
        tensors.append(_SynTensor(p + "ln2.weight", _d1(n_embd)))

    # ClippableLinear F16 input clamp scalars on a.blk.0.attn_q
    # F16(-3.5) = 0xC300, F16(3.5) = 0x4300
    tensors.append(_SynTensor("a.blk.0.attn_q.input_min", _d1(1), GGMLType.F16, 0.0, 0xC300))
    tensors.append(_SynTensor("a.blk.0.attn_q.input_max", _d1(1), GGMLType.F16, 0.0, 0x4300))

    # Output & multimodal embedder
    tensors.append(_SynTensor("a.pre_encode.out.weight", _d2(n_embd, proj_dim)))
    tensors.append(_SynTensor("a.pre_encode.out.bias", _d1(proj_dim)))
    tensors.append(_SynTensor("mm.a.soft_emb_norm.weight", _d1(proj_dim), GGMLType.F32, 1.0))
    tensors.append(_SynTensor("mm.a.input_projection.weight", _d2(proj_dim, proj_dim)))

    # Compute aligned tensor offsets
    var cur_off: UInt64 = 0
    for i in range(len(tensors)):
        tensors[i].offset = cur_off
        cur_off = align_offset(cur_off + tensors[i].n_bytes, GGUF_DEFAULT_ALIGNMENT)

    var buf = List[UInt8]()
    _w_u32(buf, GGUF_MAGIC)
    _w_u32(buf, GGUF_VERSION)
    _w_u64(buf, UInt64(len(tensors)))
    _w_u64(buf, UInt64(8))  # 8 KV entries

    # KV 1: clip.has_audio_encoder
    _w_str(buf, "clip.has_audio_encoder")
    _w_u32(buf, GGUFValueType.BOOL)
    buf.append(UInt8(1))

    # KV 2: clip.audio.projector_type
    _w_str(buf, "clip.audio.projector_type")
    _w_u32(buf, GGUFValueType.STRING)
    _w_str(buf, proj_type)

    # KV 3..8: audio hyperparameters (including bogus layer_norm_epsilon=0.05)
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

    _w_str(buf, "clip.audio.attention.layer_norm_epsilon")
    _w_u32(buf, GGUFValueType.FLOAT32)
    _w_f32(buf, 0.05)

    # Tensor infos
    for i in range(len(tensors)):
        _w_str(buf, tensors[i].name)
        _w_u32(buf, UInt32(len(tensors[i].dims)))
        for d in range(len(tensors[i].dims)):
            _w_u64(buf, tensors[i].dims[d])
        _w_u32(buf, tensors[i].dtype)
        _w_u64(buf, tensors[i].offset)

    var data_start = align_offset(UInt64(len(buf)), GGUF_DEFAULT_ALIGNMENT)
    while UInt64(len(buf)) < data_start:
        buf.append(UInt8(0))

    for i in range(len(tensors)):
        var target_off = data_start + tensors[i].offset
        while UInt64(len(buf)) < target_off:
            buf.append(UInt8(0))
        if tensors[i].dtype == GGMLType.F32:
            var n_elems = Int(tensors[i].n_bytes // 4)
            for _ in range(n_elems):
                _w_f32(buf, tensors[i].fill_f32)
        elif tensors[i].dtype == GGMLType.F16:
            var n_elems = Int(tensors[i].n_bytes // 2)
            for _ in range(n_elems):
                _w_u16(buf, tensors[i].fill_u16)

    with open(path, "w") as f:
        f.write_bytes(buf)


def test_gemma4a_mmproj_loader() raises:
    print("Testing gemma4_audio_load_mmproj with synthetic gemma4a mmproj GGUF...")
    var path = String("tests/.tmp_gemma4a_mmproj.gguf")
    _write_synthetic_gemma4a_mmproj(path, "gemma4a")

    var mm = gemma4_audio_load_mmproj(path, use_mmap=True)

    # Config checks
    assert_equal(mm.config.projector_type, "gemma4a")
    assert_true(mm.config.has_audio_encoder)
    assert_equal(mm.config.n_embd, 16)
    assert_equal(mm.config.n_ff, 32)
    assert_equal(mm.config.n_layers, 2)
    assert_equal(mm.config.n_heads, 2)
    assert_equal(mm.config.head_dim, 8)
    assert_equal(mm.config.n_mel_bins, 128)
    assert_equal(mm.config.proj_dim, 24)
    # Hardcoded 1e-6 overrides bogus 0.05 metadata
    assert_almost_equal(mm.config.norm_eps, GEMMA4_AUDIO_NORM_EPS, atol=1e-9)

    # Subsampling & projection checks
    assert_true(mm.sscp_conv_w0.is_present())
    assert_true(mm.sscp_conv_w1.is_present())
    assert_true(mm.sscp_inp_proj_w.is_present())
    assert_true(mm.audio_out_proj_w.is_present())
    assert_equal(mm.audio_out_proj_w.ne0, 16)
    assert_equal(mm.audio_out_proj_w.ne1, 24)
    assert_true(mm.mm_soft_emb_norm_w.is_present())
    assert_true(mm.mm_input_proj_w.is_present())

    # Swapped conv_norm / norm_conv verification
    assert_equal(len(mm.layers), 2)
    assert_almost_equal(mm.layers[0].norm_conv_w.as_f32_ptr()[unsafe_offset=0], Float32(1.25), atol=1e-6)
    assert_almost_equal(mm.layers[0].conv_norm_w.as_f32_ptr()[unsafe_offset=0], Float32(2.75), atol=1e-6)
    assert_almost_equal(mm.layers[1].norm_conv_w.as_f32_ptr()[unsafe_offset=0], Float32(1.50), atol=1e-6)
    assert_almost_equal(mm.layers[1].conv_norm_w.as_f32_ptr()[unsafe_offset=0], Float32(2.50), atol=1e-6)

    # ClippableLinear checks
    assert_equal(mm.clamp_count, 2)
    assert_true(mm.sscp_inp_proj_w.clamp.is_active())
    assert_true(mm.sscp_inp_proj_w.clamp.has_inp_clamp)
    assert_true(mm.sscp_inp_proj_w.clamp.has_out_clamp)
    assert_almost_equal(mm.sscp_inp_proj_w.clamp.inp_min, Float32(-6.0), atol=1e-6)
    assert_almost_equal(mm.sscp_inp_proj_w.clamp.inp_max, Float32(6.0), atol=1e-6)
    assert_almost_equal(mm.sscp_inp_proj_w.clamp.out_min, Float32(-12.0), atol=1e-6)
    assert_almost_equal(mm.sscp_inp_proj_w.clamp.out_max, Float32(12.0), atol=1e-6)

    assert_true(mm.layers[0].q_w.clamp.is_active())
    assert_true(mm.layers[0].q_w.clamp.has_inp_clamp)
    assert_true(not mm.layers[0].q_w.clamp.has_out_clamp)
    assert_almost_equal(mm.layers[0].q_w.clamp.inp_min, Float32(-3.5), atol=1e-3)
    assert_almost_equal(mm.layers[0].q_w.clamp.inp_max, Float32(3.5), atol=1e-3)
    assert_almost_equal(mm.layers[0].q_w.clamp.out_max, GEMMA4_AUDIO_FLT_MAX, atol=1.0)

    assert_true(not mm.layers[0].ff_up_w.clamp.is_active())

    mm.free()
    _unlink_file(path)
    print("  ✓ Metadata, swapped conv norms, layer weights, and ClippableLinear clamps verified")


def test_non_gemma4a_rejected() raises:
    print("Testing rejection of non-gemma4a projector types...")
    var path = String("tests/.tmp_gemma4v_mmproj.gguf")
    _write_synthetic_gemma4a_mmproj(path, "gemma4v")

    var raised = False
    try:
        var mm = gemma4_audio_load_mmproj(path, use_mmap=False)
        mm.free()
    except:
        raised = True

    _unlink_file(path)
    assert_true(raised)
    print("  ✓ Non-gemma4a projector type rejected cleanly")


def main() raises:
    print("============================================================")
    print("Gemma 4 Audio Phase 2 mmproj Loader Tests")
    print("============================================================")
    test_gemma4a_mmproj_loader()
    test_non_gemma4a_rejected()
    print("All Gemma 4 Audio Phase 2 tests passed! ✓")

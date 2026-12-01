""" Phase 6 Verification Tests for Gemma 4 Audio (`gemma4a`) Multi-Threading,
Zero-Allocation Encoder Arena, and Performance Benchmarking.

Tests:
1. Multi-thread parity (`n_threads=1` vs `n_threads=4`): verifies identical output
   shape (`[25, 64]`), finiteness, and elementwise numerical agreement (`atol=1e-5`)
   across 128-mel Conformer encoding with active `ClippableLinear` bounds.
2. Zero-allocation arena reuse: encodes 2 s audio (`199` frames -> `50` tokens),
   asserts `arena.alloc_count == 1`, re-encodes 1 s (`99` frames) and 2 s (`199` frames),
   and verifies `arena.alloc_count == 1` with exact output parity (`atol=1e-6`).
3. Performance & RTF benchmark: measures warmed 1-thread vs 4-thread encoding
   latency (ms), speedup, and Real-Time Factor (RTF) via `perf_counter_ns()`.
"""

from std.collections import List
from std.ffi import external_call
from std.math import sin, isnan, isinf
from std.memory import Pointer, bitcast
from std.memory.alloc import unsafe_alloc
from std.testing import assert_true, assert_equal, assert_almost_equal
from std.time import perf_counter_ns

from llamojo import (
    GGUF_MAGIC,
    GGUF_VERSION,
    GGUF_DEFAULT_ALIGNMENT,
    GGUFValueType,
    GGMLType,
    ggml_type_size_in_bytes,
    GEMMA4_AUDIO_SAMPLE_RATE,
    Gemma4AudioFrontendCache,
    Gemma4AudioMel,
    Gemma4AudioEmbeddings,
    Gemma4AudioEncoderArena,
    gemma4_audio_preprocess,
    gemma4_audio_load_mmproj,
    gemma4_audio_encode_with_arena,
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
        scale: Float32 = 0.03,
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


def _write_phase6_mmproj_gguf(path: String) raises:
    var n_mel = 128
    var n_embd = 64
    var n_ff = 128
    var n_layers = 2
    var n_heads = 4
    var proj_dim = 64
    var oc0 = 8
    var oc1 = 8
    # Conv2D frequency reduction: 128 -> 64 -> 32; flat_dim = 32 * 8 = 256
    var flat_dim = ((((n_mel - 1) // 2 + 1) - 1) // 2 + 1) * oc1

    var tensors = List[_SynF32Tensor]()
    tensors.append(_SynF32Tensor("a.conv1d.0.weight", _d4(3, 3, 1, oc0), 1, 0.04))
    tensors.append(_SynF32Tensor("a.conv1d.0.bias", _d1(oc0), 2, 0.01))
    tensors.append(_SynF32Tensor("a.conv1d.0.norm.weight", _d1(oc0), 3, 0.0, True, 1.0))
    tensors.append(_SynF32Tensor("a.conv1d.1.weight", _d4(3, 3, oc0, oc1), 4, 0.03))
    tensors.append(_SynF32Tensor("a.conv1d.1.bias", _d1(oc1), 5, 0.01))
    tensors.append(_SynF32Tensor("a.conv1d.1.norm.weight", _d1(oc1), 6, 0.0, True, 1.0))
    tensors.append(_SynF32Tensor("a.input_projection.weight", _d2(flat_dim, n_embd), 7, 0.03))
    tensors.append(_SynF32Tensor("a.input_projection.bias", _d1(n_embd), 8, 0.01))
    tensors.append(_SynF32Tensor("a.input_projection.input_min", _d1(1), 0, 0.0, True, -3.5))
    tensors.append(_SynF32Tensor("a.input_projection.input_max", _d1(1), 0, 0.0, True, 3.5))
    tensors.append(_SynF32Tensor("a.input_projection.output_min", _d1(1), 0, 0.0, True, -4.5))
    tensors.append(_SynF32Tensor("a.input_projection.output_max", _d1(1), 0, 0.0, True, 4.5))

    for il in range(n_layers):
        var p = "a.blk." + String(il) + "."
        var s0 = 20 + il * 30
        tensors.append(_SynF32Tensor(p + "ffn_norm.weight", _d1(n_embd), s0 + 1, 0.0, True, 1.0))
        tensors.append(_SynF32Tensor(p + "ffn_up.weight", _d2(n_embd, n_ff), s0 + 2, 0.03))
        tensors.append(_SynF32Tensor(p + "ffn_up.input_min", _d1(1), 0, 0.0, True, -6.0))
        tensors.append(_SynF32Tensor(p + "ffn_up.input_max", _d1(1), 0, 0.0, True, 6.0))
        tensors.append(_SynF32Tensor(p + "ffn_down.weight", _d2(n_ff, n_embd), s0 + 3, 0.03))
        tensors.append(_SynF32Tensor(p + "ffn_post_norm.weight", _d1(n_embd), s0 + 4, 0.0, True, 1.0))

        tensors.append(_SynF32Tensor(p + "attn_pre_norm.weight", _d1(n_embd), s0 + 5, 0.0, True, 1.0))
        tensors.append(_SynF32Tensor(p + "attn_q.weight", _d2(n_embd, n_embd), s0 + 6, 0.03))
        tensors.append(_SynF32Tensor(p + "attn_k.weight", _d2(n_embd, n_embd), s0 + 7, 0.03))
        tensors.append(_SynF32Tensor(p + "attn_v.weight", _d2(n_embd, n_embd), s0 + 8, 0.03))
        tensors.append(_SynF32Tensor(p + "per_dim_scale.weight", _d1(n_embd // n_heads), s0 + 9, 0.0, True, 1.0))
        tensors.append(_SynF32Tensor(p + "per_dim_k_scale.weight", _d1(n_embd // n_heads), s0 + 10, 0.0, True, 1.0))
        tensors.append(_SynF32Tensor(p + "attn_k_rel.weight", _d2(n_embd, n_embd), s0 + 11, 0.02))
        tensors.append(_SynF32Tensor(p + "attn_out.weight", _d2(n_embd, n_embd), s0 + 12, 0.03))
        tensors.append(_SynF32Tensor(p + "attn_post_norm.weight", _d1(n_embd), s0 + 13, 0.0, True, 1.0))

        tensors.append(_SynF32Tensor(p + "conv_norm.weight", _d1(n_embd), s0 + 14, 0.0, True, 1.0))
        tensors.append(_SynF32Tensor(p + "conv_pw1.weight", _d2(n_embd, n_embd * 2), s0 + 15, 0.03))
        tensors.append(_SynF32Tensor(p + "conv_dw.weight", _d2(5, n_embd), s0 + 16, 0.04))
        tensors.append(_SynF32Tensor(p + "norm_conv.weight", _d1(n_embd), s0 + 17, 0.0, True, 1.0))
        tensors.append(_SynF32Tensor(p + "conv_pw2.weight", _d2(n_embd, n_embd), s0 + 18, 0.03))

        tensors.append(_SynF32Tensor(p + "ffn_norm_1.weight", _d1(n_embd), s0 + 19, 0.0, True, 1.0))
        tensors.append(_SynF32Tensor(p + "ffn_up_1.weight", _d2(n_embd, n_ff), s0 + 20, 0.03))
        tensors.append(_SynF32Tensor(p + "ffn_down_1.weight", _d2(n_ff, n_embd), s0 + 21, 0.03))
        tensors.append(_SynF32Tensor(p + "ffn_post_norm_1.weight", _d1(n_embd), s0 + 22, 0.0, True, 1.0))
        tensors.append(_SynF32Tensor(p + "ln2.weight", _d1(n_embd), s0 + 23, 0.0, True, 1.0))

    tensors.append(_SynF32Tensor("a.pre_encode.out.weight", _d2(n_embd, proj_dim), 90, 0.03))
    tensors.append(_SynF32Tensor("a.pre_encode.out.bias", _d1(proj_dim), 91, 0.01))
    tensors.append(_SynF32Tensor("mm.a.soft_emb_norm.weight", _d1(proj_dim), 92, 0.0, True, 1.0))
    tensors.append(_SynF32Tensor("mm.a.input_projection.weight", _d2(proj_dim, proj_dim), 93, 0.03))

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


def _make_sine_pcm(seconds: Int) -> List[Float32]:
    var n = seconds * GEMMA4_AUDIO_SAMPLE_RATE
    var pcm = List[Float32]()
    pcm.reserve(n)
    for i in range(n):
        var t = Float64(i) / Float64(GEMMA4_AUDIO_SAMPLE_RATE)
        var s = 0.35 * sin(2.0 * 3.141592653589793 * 440.0 * t) + 0.15 * sin(
            2.0 * 3.141592653589793 * 880.0 * t
        )
        pcm.append(Float32(s))
    return pcm^


def main() raises:
    print("============================================================")
    print("Gemma 4 Audio Phase 6 Optimization & Arena Tests")
    print("============================================================")

    var path = String("models/llamojo_p6_mmproj.gguf")
    _write_phase6_mmproj_gguf(path)

    var mm = gemma4_audio_load_mmproj(path, use_mmap=True)
    var fe = Gemma4AudioFrontendCache()

    var pcm_1s = _make_sine_pcm(1)
    var pcm_2s = _make_sine_pcm(2)

    var chunks_1s = gemma4_audio_preprocess(pcm_1s, fe, workers=4)
    var chunks_2s = gemma4_audio_preprocess(pcm_2s, fe, workers=4)
    assert_equal(len(chunks_1s), 1)
    assert_equal(len(chunks_2s), 1)
    assert_equal(chunks_1s[0].n_len, 99)
    assert_equal(chunks_2s[0].n_len, 199)

    # Test 1: Multi-thread parity (1 thread vs 4 threads on 1 s -> [25, 64])
    print("1. Testing multi-thread Conformer parity (1T vs 4T on 99 frames -> 25 tokens)...")
    var arena_1t = Gemma4AudioEncoderArena()
    var arena_4t = Gemma4AudioEncoderArena()
    var emb_1t = Gemma4AudioEmbeddings()
    var emb_4t = Gemma4AudioEmbeddings()

    assert_true(gemma4_audio_encode_with_arena(mm, chunks_1s[0], arena_1t, emb_1t, n_threads=1))
    assert_true(gemma4_audio_encode_with_arena(mm, chunks_1s[0], arena_4t, emb_4t, n_threads=4))
    assert_equal(emb_1t.n_tokens, 25)
    assert_equal(emb_1t.dim, 64)
    assert_equal(emb_4t.n_tokens, 25)
    assert_equal(emb_4t.dim, 64)

    var max_diff: Float32 = 0.0
    for i in range(emb_1t.n_tokens * emb_1t.dim):
        var a = emb_1t.data[unsafe_offset=i]
        var b = emb_4t.data[unsafe_offset=i]
        assert_true(not isnan(a) and not isinf(a))
        assert_true(not isnan(b) and not isinf(b))
        var d = a - b if a >= b else b - a
        if d > max_diff:
            max_diff = d
        assert_almost_equal(a, b, atol=1e-5)
    print("  ✓ 1T vs 4T parity verified (shape=[25, 64], max_diff=", max_diff, ")")

    # Test 2: Zero-allocation arena reuse across 2s -> 1s -> 2s
    print("2. Testing zero-allocation arena reuse across 2s -> 1s -> 2s...")
    var arena_reuse = Gemma4AudioEncoderArena()
    var emb_2s_a = Gemma4AudioEmbeddings()
    var emb_1s_r = Gemma4AudioEmbeddings()
    var emb_2s_b = Gemma4AudioEmbeddings()

    assert_true(gemma4_audio_encode_with_arena(mm, chunks_2s[0], arena_reuse, emb_2s_a, n_threads=4))
    assert_equal(emb_2s_a.n_tokens, 50)
    assert_equal(arena_reuse.alloc_count, 1)

    assert_true(gemma4_audio_encode_with_arena(mm, chunks_1s[0], arena_reuse, emb_1s_r, n_threads=4))
    assert_equal(emb_1s_r.n_tokens, 25)
    assert_equal(arena_reuse.alloc_count, 1)

    assert_true(gemma4_audio_encode_with_arena(mm, chunks_2s[0], arena_reuse, emb_2s_b, n_threads=4))
    assert_equal(emb_2s_b.n_tokens, 50)
    assert_equal(arena_reuse.alloc_count, 1)

    for i in range(emb_2s_a.n_tokens * emb_2s_a.dim):
        assert_almost_equal(
            emb_2s_a.data[unsafe_offset=i],
            emb_2s_b.data[unsafe_offset=i],
            atol=1e-6,
        )
    print("  ✓ Zero-alloc reuse verified (alloc_count=", arena_reuse.alloc_count, ", exact 2s output parity)")

    # Test 3: Built-in timing for 1T vs 4T on 2 s audio
    print("3. Measuring warmed-up 1T vs 4T encoding latency on 2 s audio (50 tokens)...")
    # Warmup
    assert_true(gemma4_audio_encode_with_arena(mm, chunks_2s[0], arena_1t, emb_1t, n_threads=1))
    assert_true(gemma4_audio_encode_with_arena(mm, chunks_2s[0], arena_4t, emb_4t, n_threads=4))

    var t0 = perf_counter_ns()
    assert_true(gemma4_audio_encode_with_arena(mm, chunks_2s[0], arena_1t, emb_1t, n_threads=1))
    var t1 = perf_counter_ns()

    var t2 = perf_counter_ns()
    assert_true(gemma4_audio_encode_with_arena(mm, chunks_2s[0], arena_4t, emb_4t, n_threads=4))
    var t3 = perf_counter_ns()

    var ms_1t = Float64(t1 - t0) / 1e6
    var ms_4t = Float64(t3 - t2) / 1e6
    assert_true(ms_1t > 0.0 and ms_4t > 0.0)
    var speedup = ms_1t / ms_4t
    var rtf_1t = (ms_1t / 1000.0) / 2.0
    var rtf_4t = (ms_4t / 1000.0) / 2.0
    print(
        "  ✓ 2s encode (128x199 -> 50x64, 2 layers): 1T=",
        ms_1t,
        "ms (RTF=",
        rtf_1t,
        "), 4T=",
        ms_4t,
        "ms (RTF=",
        rtf_4t,
        "), speedup=",
        speedup,
        "x",
    )

    emb_1t.free()
    emb_4t.free()
    emb_2s_a.free()
    emb_1s_r.free()
    emb_2s_b.free()
    arena_1t.free()
    arena_4t.free()
    arena_reuse.free()
    for i in range(len(chunks_1s)):
        chunks_1s[i].free()
    for i in range(len(chunks_2s)):
        chunks_2s[i].free()
    fe.free()
    mm.free()
    _unlink_file(path)

    print("All Gemma 4 Audio Phase 6 tests passed! ✓")

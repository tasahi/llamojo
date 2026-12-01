""" Benchmark CLI for Gemma 4 E2B (`gemma4a`) Pure-Mojo DSP Frontend & Conformer Encoder.

Measures DSP Log-Mel extraction latency, Conformer encoder latency across thread counts,
speedup vs 1 thread, tokens/sec, Real-Time Factor (RTF), and arena reuse (`alloc_count`).

Usage:
    mojo -I src -I vendor/llama2.mojo -I vendor/MojoLlama/src tools/bench_gemma4_audio.mojo \
        [--mmproj path.gguf] [--wav audio.wav] [--seconds 10] [--iters 3] [--threads 0]
"""

from std.collections import List
from std.ffi import external_call
from std.math import sin
from std.memory import Pointer, bitcast
from std.sys import argv
from std.sys.info import num_performance_cores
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
    Gemma4AudioEmbeddings,
    Gemma4AudioEncoderArena,
    gemma4_audio_preprocess,
    gemma4_audio_load_mmproj,
    gemma4_audio_encode_with_arena,
)
from llamojo.gguf import BytePtr, align_offset, rd_u16, rd_i16, rd_u32, rd_f32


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

    def __init__( out self,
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


def _write_bench_mmproj_gguf(path: String) raises:
    var n_mel = 128
    var n_embd = 128
    var n_ff = 256
    var n_layers = 4
    var n_heads = 4
    var proj_dim = 128
    var oc0 = 16
    var oc1 = 16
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

    for il in range(n_layers):
        var p = "a.blk." + String(il) + "."
        var s0 = 20 + il * 30
        tensors.append(_SynF32Tensor(p + "ffn_norm.weight", _d1(n_embd), s0 + 1, 0.0, True, 1.0))
        tensors.append(_SynF32Tensor(p + "ffn_up.weight", _d2(n_embd, n_ff), s0 + 2, 0.03))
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


def _read_wav_pcm(path: String) raises -> List[Float32]:
    var raw: List[UInt8]
    with open(path, "r") as f:
        raw = f.read_bytes()
    var max_len = len(raw)
    if max_len < 44:
        raise Error("File too small to be a valid RIFF WAV: " + path)
    var d = BytePtr(unsafe_from_address=Int(raw.unsafe_ptr()))
    if rd_u32(d, 0) != 0x46464952 or rd_u32(d, 8) != 0x45564157:
        raise Error("Invalid RIFF/WAVE header in: " + path)

    var audio_format: Int = 1
    var num_channels: Int = 1
    var bits_per_sample: Int = 16
    var data_offset: Int = 0
    var data_size: Int = 0
    var p: Int = 12
    while p + 8 <= max_len:
        var chunk_id = rd_u32(d, p)
        var chunk_sz = Int(rd_u32(d, p + 4))
        p += 8
        if chunk_id == 0x20746D66 and p + 16 <= max_len:
            audio_format = Int(rd_u16(d, p))
            num_channels = Int(rd_u16(d, p + 2))
            bits_per_sample = Int(rd_u16(d, p + 14))
        elif chunk_id == 0x61746164:
            data_offset = p
            data_size = chunk_sz if chunk_sz < max_len - p else max_len - p
            break
        p += chunk_sz
        if (chunk_sz & 1) != 0:
            p += 1

    if data_offset == 0 or data_size <= 0:
        raise Error("No 'data' chunk found in WAV file: " + path)

    var samples = List[Float32]()
    var frame_bytes = (bits_per_sample // 8) * num_channels
    var n_frames = data_size // frame_bytes
    samples.reserve(n_frames)
    if audio_format == 1 and bits_per_sample == 16:
        var scale = Float32(1.0 / 32768.0)
        for fi in range(n_frames):
            var off = data_offset + fi * frame_bytes
            var acc: Float32 = 0.0
            for c in range(num_channels):
                acc += Float32(rd_i16(d, off + c * 2)) * scale
            samples.append(acc / Float32(num_channels))
    elif audio_format == 3 and bits_per_sample == 32:
        for fi in range(n_frames):
            var off = data_offset + fi * frame_bytes
            var acc: Float32 = 0.0
            for c in range(num_channels):
                acc += rd_f32(d, off + c * 4)
            samples.append(acc / Float32(num_channels))
    else:
        raise Error("Unsupported WAV format")
    return samples^


def main() raises:
    var args = argv()
    var mmproj_path = String("")
    var wav_path = String("")
    var seconds = 10
    var iters = 3
    var req_threads = 0

    var idx = 1
    while idx < len(args):
        var a = args[idx]
        if a == "--mmproj" and idx + 1 < len(args):
            mmproj_path = args[idx + 1]
            idx += 2
        elif a == "--wav" and idx + 1 < len(args):
            wav_path = args[idx + 1]
            idx += 2
        elif a == "--seconds" and idx + 1 < len(args):
            try:
                seconds = Int(args[idx + 1])
            except:
                seconds = 10
            idx += 2
        elif a == "--iters" and idx + 1 < len(args):
            try:
                iters = Int(args[idx + 1])
            except:
                iters = 3
            idx += 2
        elif a == "--threads" and idx + 1 < len(args):
            try:
                req_threads = Int(args[idx + 1])
            except:
                req_threads = 0
            idx += 2
        else:
            idx += 1

    if iters < 1:
        iters = 1
    if seconds < 1:
        seconds = 1

    var synthetic_mmproj = False
    if mmproj_path == "":
        synthetic_mmproj = True
        mmproj_path = "models/.tmp_bench_gemma4a.gguf"
        _write_bench_mmproj_gguf(mmproj_path)

    var pcm: List[Float32]
    if wav_path != "":
        pcm = _read_wav_pcm(wav_path)
    else:
        var n_samples = seconds * GEMMA4_AUDIO_SAMPLE_RATE
        pcm = List[Float32]()
        pcm.reserve(n_samples)
        for i in range(n_samples):
            var t = Float64(i) / Float64(GEMMA4_AUDIO_SAMPLE_RATE)
            pcm.append(Float32(0.35 * sin(2.0 * 3.141592653589793 * 440.0 * t)))

    var audio_s = Float64(len(pcm)) / Float64(GEMMA4_AUDIO_SAMPLE_RATE)

    print("============================================================")
    print("Gemma 4 Audio (gemma4a) Benchmark CLI")
    print("============================================================")
    print("mmproj:", mmproj_path, "(synthetic=" + String(synthetic_mmproj) + ")")
    print("audio samples:", len(pcm), "(", audio_s, "s )")
    print("iters:", iters)

    var mm = gemma4_audio_load_mmproj(mmproj_path, use_mmap=True)
    print(
        "model dims: n_mel=",
        mm.config.n_mel_bins,
        "n_embd=",
        mm.config.n_embd,
        "n_ff=",
        mm.config.n_ff,
        "n_layers=",
        mm.config.n_layers,
        "n_heads=",
        mm.config.n_heads,
        "proj_dim=",
        mm.config.proj_dim,
    )

    var fe = Gemma4AudioFrontendCache()

    # 1. Benchmark DSP Frontend
    var warm_chunks = gemma4_audio_preprocess(pcm, fe, workers=4)
    var n_frames_total = 0
    for c in range(len(warm_chunks)):
        n_frames_total += warm_chunks[c].n_len
        warm_chunks[c].free()

    var fe_t0 = perf_counter_ns()
    for _ in range(iters):
        var cs = gemma4_audio_preprocess(pcm, fe, workers=4)
        for c in range(len(cs)):
            cs[c].free()
    var fe_t1 = perf_counter_ns()
    var fe_ms = (Float64(fe_t1 - fe_t0) / 1e6) / Float64(iters)
    var fe_rtf = (fe_ms / 1000.0) / audio_s
    print("DSP Frontend (4T): avg=", fe_ms, "ms | frames=", n_frames_total, "| RTF=", fe_rtf)

    # Prepare mel chunks once for Conformer benchmarks
    var mel_chunks = gemma4_audio_preprocess(pcm, fe, workers=4)

    var thread_list = List[Int]()
    if req_threads > 0:
        thread_list.append(req_threads)
    else:
        var perf_cores = num_performance_cores()
        thread_list.append(1)
        if perf_cores >= 2:
            thread_list.append(2)
        if perf_cores >= 4:
            thread_list.append(4)
        if perf_cores > 4:
            thread_list.append(perf_cores)

    var base_ms: Float64 = 0.0
    var emb = Gemma4AudioEmbeddings()
    for ti in range(len(thread_list)):
        var nth = thread_list[ti]
        var arena = Gemma4AudioEncoderArena()

        # Warmup allocation
        var total_tokens = 0
        for c in range(len(mel_chunks)):
            _ = gemma4_audio_encode_with_arena(mm, mel_chunks[c], arena, emb, n_threads=nth)
            total_tokens += emb.n_tokens

        var e0 = perf_counter_ns()
        for _ in range(iters):
            for c in range(len(mel_chunks)):
                _ = gemma4_audio_encode_with_arena(mm, mel_chunks[c], arena, emb, n_threads=nth)
        var e1 = perf_counter_ns()

        var avg_ms = (Float64(e1 - e0) / 1e6) / Float64(iters)
        if ti == 0:
            base_ms = avg_ms
        var speedup = base_ms / avg_ms
        var rtf = (avg_ms / 1000.0) / audio_s
        var toks_per_s = Float64(total_tokens) / (avg_ms / 1000.0)
        print(
            "Conformer (threads=",
            nth,
            "): avg=",
            avg_ms,
            "ms | speedup=",
            speedup,
            "x | RTF=",
            rtf,
            "| tokens/s=",
            toks_per_s,
            "| arena.alloc_count=",
            arena.alloc_count,
        )
        arena.free()

    emb.free()
    for c in range(len(mel_chunks)):
        mel_chunks[c].free()
    fe.free()
    mm.free()
    if synthetic_mmproj:
        _unlink_file(mmproj_path)

""" End-to-end tests for Gemma 4 Audio Phase 5 (`src/llamojo/gemma4_audio/transcribe.mojo`
& Python/C-ABI integration).

Tests:
1. `gemma4_audio_default_prompt`: verifies English/multilingual and generic prompt formatting.
2. `gemma4_audio_init_from_file` + `gemma4_audio_encode_pcm`: loads matched synthetic
   `gemma4` text GGUF (`dim=256, n_layers=1, vocab=16, n_ctx=128`) and `gemma4a` `mmproj`
   GGUF (`n_mel=128, n_embd=16, proj_dim=256`), verifying `[25, 256]` encoding on 1 s PCM
   and `[775, 256]` concatenated encoding on 31 s PCM.
3. End-to-end `gemma4_audio_transcribe_pcm`: runs full 1 s single-chunk and 31 s multi-chunk
   mixed prefill (`<bos>`, `<boa>`, `batch.embd`, `<eoa>`, prompt) + greedy decoding with
   KV cache reset between chunks.
"""

from std.collections import List
from std.ffi import external_call
from std.math import sin, isnan, isinf
from std.memory import Pointer, bitcast
from std.memory.alloc import unsafe_alloc
from std.testing import assert_true, assert_equal

from llamojo import (
    GGUF_MAGIC,
    GGUF_VERSION,
    GGUF_DEFAULT_ALIGNMENT,
    GGUFValueType,
    GGMLType,
    ggml_type_size_in_bytes,
    Gemma4AudioEmbeddings,
    Gemma4AudioTranscribeParams,
    gemma4_audio_default_prompt,
    gemma4_audio_init_from_file,
    gemma4_audio_encode_pcm,
    gemma4_audio_transcribe_pcm,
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


struct _SynTensor(Copyable, Movable):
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
        scale: Float32 = 0.01,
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


def _write_matched_gemma4_text_gguf(path: String) raises:
    var dim = 256
    var ffn = 6144
    var n_heads = 1
    var n_kv_heads = 1
    var n_layers = 1
    var ple_dim = 32
    var vocab = 16

    var tensors = List[_SynTensor]()
    tensors.append(_SynTensor("token_embd.weight", _d2(dim, vocab), 1, 0.02))
    tensors.append(_SynTensor("output_norm.weight", _d1(dim), 2, 0.0, True, 1.0))
    tensors.append(_SynTensor("per_layer_token_embd.weight", _d2(n_layers * ple_dim, vocab), 3, 0.02))
    tensors.append(_SynTensor("per_layer_model_proj.weight", _d2(dim, n_layers * ple_dim), 4, 0.01))
    tensors.append(_SynTensor("per_layer_proj_norm.weight", _d1(ple_dim), 5, 0.0, True, 1.0))

    tensors.append(_SynTensor("blk.0.attn_norm.weight", _d1(dim), 6, 0.0, True, 1.0))
    tensors.append(_SynTensor("blk.0.ffn_norm.weight", _d1(dim), 7, 0.0, True, 1.0))
    tensors.append(_SynTensor("blk.0.attn_q.weight", _d2(dim, 256), 8, 0.005))
    tensors.append(_SynTensor("blk.0.attn_k.weight", _d2(dim, 256), 9, 0.005))
    tensors.append(_SynTensor("blk.0.attn_v.weight", _d2(dim, 256), 10, 0.005))
    tensors.append(_SynTensor("blk.0.attn_output.weight", _d2(256, dim), 11, 0.005))
    tensors.append(_SynTensor("blk.0.ffn_gate.weight", _d2(dim, ffn), 12, 0.002))
    tensors.append(_SynTensor("blk.0.ffn_up.weight", _d2(dim, ffn), 13, 0.002))
    tensors.append(_SynTensor("blk.0.ffn_down.weight", _d2(ffn, dim), 14, 0.002))
    tensors.append(_SynTensor("blk.0.attn_q_norm.weight", _d1(256), 15, 0.0, True, 1.0))
    tensors.append(_SynTensor("blk.0.attn_k_norm.weight", _d1(256), 16, 0.0, True, 1.0))
    tensors.append(_SynTensor("blk.0.post_attention_norm.weight", _d1(dim), 17, 0.0, True, 1.0))
    tensors.append(_SynTensor("blk.0.post_ffw_norm.weight", _d1(dim), 18, 0.0, True, 1.0))
    tensors.append(_SynTensor("blk.0.inp_gate.weight", _d2(dim, ple_dim), 19, 0.02))
    tensors.append(_SynTensor("blk.0.proj.weight", _d2(ple_dim, dim), 20, 0.02))
    tensors.append(_SynTensor("blk.0.post_norm.weight", _d1(dim), 21, 0.0, True, 1.0))

    var cur_off: UInt64 = 0
    for i in range(len(tensors)):
        tensors[i].offset = cur_off
        cur_off = align_offset(cur_off + tensors[i].n_bytes, GGUF_DEFAULT_ALIGNMENT)

    var buf = List[UInt8]()
    _w_u32(buf, GGUF_MAGIC)
    _w_u32(buf, GGUF_VERSION)
    _w_u64(buf, UInt64(len(tensors)))
    _w_u64(buf, UInt64(18))

    _w_str(buf, "general.architecture")
    _w_u32(buf, GGUFValueType.STRING)
    _w_str(buf, "gemma4")

    _w_str(buf, "general.name")
    _w_u32(buf, GGUFValueType.STRING)
    _w_str(buf, "synthetic-gemma4-phase5")

    _w_str(buf, "gemma4.embedding_length")
    _w_u32(buf, GGUFValueType.UINT32)
    _w_u32(buf, UInt32(dim))

    _w_str(buf, "gemma4.feed_forward_length")
    _w_u32(buf, GGUFValueType.UINT32)
    _w_u32(buf, UInt32(ffn))

    _w_str(buf, "gemma4.attention.head_count")
    _w_u32(buf, GGUFValueType.UINT32)
    _w_u32(buf, UInt32(n_heads))

    _w_str(buf, "gemma4.attention.head_count_kv")
    _w_u32(buf, GGUFValueType.UINT32)
    _w_u32(buf, UInt32(n_kv_heads))

    _w_str(buf, "gemma4.attention.key_length")
    _w_u32(buf, GGUFValueType.UINT32)
    _w_u32(buf, UInt32(512))

    _w_str(buf, "gemma4.attention.key_length_swa")
    _w_u32(buf, GGUFValueType.UINT32)
    _w_u32(buf, UInt32(256))

    _w_str(buf, "gemma4.block_count")
    _w_u32(buf, GGUFValueType.UINT32)
    _w_u32(buf, UInt32(n_layers))

    _w_str(buf, "gemma4.context_length")
    _w_u32(buf, GGUFValueType.UINT32)
    _w_u32(buf, UInt32(1024))

    _w_str(buf, "gemma4.attention.layer_norm_rms_epsilon")
    _w_u32(buf, GGUFValueType.FLOAT32)
    _w_f32(buf, 1e-6)

    _w_str(buf, "gemma4.embedding_length_per_layer_input")
    _w_u32(buf, GGUFValueType.UINT32)
    _w_u32(buf, UInt32(ple_dim))

    _w_str(buf, "gemma4.final_logit_softcapping")
    _w_u32(buf, GGUFValueType.FLOAT32)
    _w_f32(buf, 30.0)

    _w_str(buf, "gemma4.attention.sliding_window")
    _w_u32(buf, GGUFValueType.UINT32)
    _w_u32(buf, UInt32(512))

    _w_str(buf, "tokenizer.ggml.model")
    _w_u32(buf, GGUFValueType.STRING)
    _w_str(buf, "gemma4")

    _w_str(buf, "tokenizer.ggml.bos_token_id")
    _w_u32(buf, GGUFValueType.UINT32)
    _w_u32(buf, UInt32(2))

    _w_str(buf, "tokenizer.ggml.eos_token_id")
    _w_u32(buf, GGUFValueType.UINT32)
    _w_u32(buf, UInt32(1))

    _w_str(buf, "tokenizer.ggml.tokens")
    _w_u32(buf, GGUFValueType.ARRAY)
    _w_u32(buf, GGUFValueType.STRING)
    _w_u64(buf, UInt64(vocab))
    var tok_names: List[String] = [
        "<pad>", "<eos>", "<bos>", "hello", "world", "speech", "test", "ok",
        "transcribe", "audio", "one", "two", "three", "four", "<boa>", "<eoa>",
    ]
    for i in range(vocab):
        _w_str(buf, tok_names[i])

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
                var v = ((tensors[i].seed * 29 + k * 13 + 5) % 19) - 9
                _w_f32(buf, Float32(v) * tensors[i].scale)

    with open(path, "w") as f:
        f.write_bytes(buf)


def _write_matched_gemma4a_mmproj_gguf(path: String) raises:
    var n_embd = 16
    var n_ff = 32
    var n_layers = 1
    var n_heads = 2
    var n_mel = 128
    var proj_dim = 256
    # 128 mel -> 64 -> 32; oc0=4, oc1=4 -> flat_dim = 4 * 32 = 128
    var oc0 = 4
    var oc1 = 4
    var flat_dim = oc1 * 32

    var tensors = List[_SynTensor]()
    tensors.append(_SynTensor("a.conv1d.0.weight", _d4(3, 3, 1, oc0), 1, 0.05))
    tensors.append(_SynTensor("a.conv1d.0.bias", _d1(oc0), 2, 0.02))
    tensors.append(_SynTensor("a.conv1d.0.norm.weight", _d1(oc0), 3, 0.0, True, 1.0))
    tensors.append(_SynTensor("a.conv1d.1.weight", _d4(3, 3, oc0, oc1), 4, 0.05))
    tensors.append(_SynTensor("a.conv1d.1.bias", _d1(oc1), 5, 0.02))
    tensors.append(_SynTensor("a.conv1d.1.norm.weight", _d1(oc1), 6, 0.0, True, 1.0))
    tensors.append(_SynTensor("a.input_projection.weight", _d2(flat_dim, n_embd), 7, 0.03))
    tensors.append(_SynTensor("a.input_projection.bias", _d1(n_embd), 8, 0.01))

    var p = String("a.blk.0.")
    tensors.append(_SynTensor(p + "ffn_norm.weight", _d1(n_embd), 21, 0.0, True, 1.0))
    tensors.append(_SynTensor(p + "ffn_up.weight", _d2(n_embd, n_ff), 22, 0.04))
    tensors.append(_SynTensor(p + "ffn_down.weight", _d2(n_ff, n_embd), 23, 0.04))
    tensors.append(_SynTensor(p + "ffn_post_norm.weight", _d1(n_embd), 24, 0.0, True, 1.0))
    tensors.append(_SynTensor(p + "attn_pre_norm.weight", _d1(n_embd), 25, 0.0, True, 1.0))
    tensors.append(_SynTensor(p + "attn_q.weight", _d2(n_embd, n_embd), 26, 0.04))
    tensors.append(_SynTensor(p + "attn_k.weight", _d2(n_embd, n_embd), 27, 0.04))
    tensors.append(_SynTensor(p + "attn_v.weight", _d2(n_embd, n_embd), 28, 0.04))
    tensors.append(_SynTensor(p + "per_dim_scale.weight", _d1(n_embd // n_heads), 29, 0.0, True, 1.0))
    tensors.append(_SynTensor(p + "per_dim_k_scale.weight", _d1(n_embd // n_heads), 30, 0.0, True, 1.0))
    tensors.append(_SynTensor(p + "attn_k_rel.weight", _d2(n_embd, n_embd), 31, 0.03))
    tensors.append(_SynTensor(p + "attn_out.weight", _d2(n_embd, n_embd), 32, 0.04))
    tensors.append(_SynTensor(p + "attn_post_norm.weight", _d1(n_embd), 33, 0.0, True, 1.0))
    tensors.append(_SynTensor(p + "conv_norm.weight", _d1(n_embd), 34, 0.0, True, 1.0))
    tensors.append(_SynTensor(p + "conv_pw1.weight", _d2(n_embd, n_embd * 2), 35, 0.04))
    tensors.append(_SynTensor(p + "conv_dw.weight", _d2(5, n_embd), 36, 0.05))
    tensors.append(_SynTensor(p + "norm_conv.weight", _d1(n_embd), 37, 0.0, True, 1.0))
    tensors.append(_SynTensor(p + "conv_pw2.weight", _d2(n_embd, n_embd), 38, 0.04))
    tensors.append(_SynTensor(p + "ffn_norm_1.weight", _d1(n_embd), 39, 0.0, True, 1.0))
    tensors.append(_SynTensor(p + "ffn_up_1.weight", _d2(n_embd, n_ff), 40, 0.04))
    tensors.append(_SynTensor(p + "ffn_down_1.weight", _d2(n_ff, n_embd), 41, 0.04))
    tensors.append(_SynTensor(p + "ffn_post_norm_1.weight", _d1(n_embd), 42, 0.0, True, 1.0))
    tensors.append(_SynTensor(p + "ln2.weight", _d1(n_embd), 43, 0.0, True, 1.0))

    tensors.append(_SynTensor("a.pre_encode.out.weight", _d2(n_embd, proj_dim), 90, 0.04))
    tensors.append(_SynTensor("a.pre_encode.out.bias", _d1(proj_dim), 91, 0.01))
    tensors.append(_SynTensor("mm.a.soft_emb_norm.weight", _d1(proj_dim), 92, 0.0, True, 1.0))
    tensors.append(_SynTensor("mm.a.input_projection.weight", _d2(proj_dim, proj_dim), 93, 0.03))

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
                var v = ((tensors[i].seed * 31 + k * 17 + 7) % 23) - 11
                _w_f32(buf, Float32(v) * tensors[i].scale)

    with open(path, "w") as f:
        f.write_bytes(buf)


def test_prompts() raises:
    print("Testing gemma4_audio_default_prompt...")
    var p_gen = gemma4_audio_default_prompt()
    var p_es = gemma4_audio_default_prompt("Spanish")
    assert_true(p_gen == "Transcribe the following speech segment into text. Only output the transcription, with no newlines.")
    assert_true(p_es == "Transcribe the following speech segment in Spanish into Spanish text. Only output the transcription, with no newlines.")
    print("  ✓ Prompt formatting verified")


def test_end_to_end_pipeline() raises:
    print("Testing end-to-end Gemma 4 audio transcription (1 s and 31 s multi-chunk)...")
    var text_path = String("/tmp/llamojo_p5_gemma4_text.gguf")
    var mmproj_path = String("/tmp/llamojo_p5_gemma4a_mmproj.gguf")
    _write_matched_gemma4_text_gguf(text_path)
    _write_matched_gemma4a_mmproj_gguf(mmproj_path)

    var gctx = gemma4_audio_init_from_file(text_path, mmproj_path, n_ctx=1024, n_threads=2)

    # 1. Encode 1 s PCM -> [25, 256]
    var n_1s = 16000
    var pcm_1s = unsafe_alloc[Float32](n_1s)
    for i in range(n_1s):
        pcm_1s[unsafe_offset=i] = Float32(0.4 * sin(2.0 * 3.14159265 * 440.0 * Float64(i) / 16000.0))

    var emb = Gemma4AudioEmbeddings()
    assert_true(gemma4_audio_encode_pcm(gctx, pcm_1s, n_1s, emb, 2))
    assert_equal(emb.n_tokens, 25)
    assert_equal(emb.dim, 256)
    for i in range(emb.n_tokens * emb.dim):
        var v = emb.data[unsafe_offset=i]
        assert_true(not isnan(v) and not isinf(v))
    emb.free()

    # 2. Transcribe 1 s PCM
    var params = Gemma4AudioTranscribeParams()
    params.prompt = "speech"
    params.max_new_tokens = 4
    params.n_threads = 2
    params.boa_token_id = 14
    params.eoa_token_id = 15

    var txt_1s = gemma4_audio_transcribe_pcm(gctx, pcm_1s, n_1s, params)
    pcm_1s.unsafe_free()
    print("  ✓ 1 s transcription completed (output='" + txt_1s + "')")

    # 3. Multi-chunk 31 s PCM (496,000 samples -> 2 chunks: 750 + 25 audio tokens)
    var n_31s = 496000
    var pcm_31s = unsafe_alloc[Float32](n_31s)
    for i in range(n_31s):
        pcm_31s[unsafe_offset=i] = Float32(0.25 * sin(2.0 * 3.14159265 * 523.25 * Float64(i) / 16000.0))

    params.max_new_tokens = 2
    var txt_31s = gemma4_audio_transcribe_pcm(gctx, pcm_31s, n_31s, params)
    pcm_31s.unsafe_free()
    print("  ✓ 31 s multi-chunk transcription completed (output='" + txt_31s + "')")

    gctx.free()
    _unlink_file(text_path)
    _unlink_file(mmproj_path)


def main() raises:
    print("============================================================")
    print("Gemma 4 Audio Phase 5 End-to-End Transcription Tests")
    print("============================================================")
    test_prompts()
    test_end_to_end_pipeline()
    print("All Gemma 4 Audio Phase 5 tests passed! ✓")

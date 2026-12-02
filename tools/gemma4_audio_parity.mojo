""" Gemma 4 audio (gemma4a) parity against Hugging Face transformers.

Inputs come from `tools/gemma4_audio_reference.py`: a Gemma 4 checkpoint (random or real),
its `mmproj` converted with llama.cpp's `convert_hf_to_gguf.py --mmproj`, and a reference dir:

    pcm.bin    float32 [n_samples]       16 kHz mono input
    mel.bin    float32 [n_frames, 128]   Gemma4AudioFeatureExtractor
    emb.bin    float32 [n_tok, D_text]   embed_audio(audio_tower(mel))
    meta.txt   "n_samples n_frames n_tok D_text n_valid_tok"

Usage:
    mojo run -I src -I vendor/llama2.mojo -I vendor/MojoLlama/src tools/gemma4_audio_parity.mojo \
        <mmproj.gguf> <reference_dir> [threads] [text.gguf n_generate]

With a text GGUF, step 4 runs the transcription decoder on the HF mel (greedy, not stopping at
EOS) and writes prompt_prefix.bin / prompt_suffix.bin / gen_mojo.bin (int32) and
logits_mojo.bin (float32 [vocab]) for `gemma4_audio_reference.py --decode` to compare.
"""

from std.sys import argv
from std.math import abs, sqrt
from std.memory import Pointer
from std.time import perf_counter_ns
from llamojo.gemma4_audio import (
    Gemma4AudioFrontendCache,
    Gemma4AudioMel,
    Gemma4AudioEmbeddings,
    gemma4_audio_preprocess,
    gemma4_audio_load_mmproj,
    gemma4_audio_encode,
    Gemma4AudioTranscribeParams,
    gemma4_audio_init_from_file,
    gemma4_audio_transcribe_chunk,
    gemma4_audio_prompt_tokens,
)

comptime FloatPtr = Pointer[Float32, MutUntrackedOrigin]


def _read_f32(path: String) raises -> List[Float32]:
    var b: List[UInt8]
    with open(path, "r") as f:
        b = f.read_bytes()
    var out = List[Float32]()
    var p = b.unsafe_ptr().bitcast[Float32]()
    for i in range(len(b) // 4):
        out.append(p[unsafe_offset=i])
    return out^


def _write_i32(path: String, ids: List[Int32]) raises:
    with open(path, "w") as fo:
        fo.write_bytes(Span(unsafe_ptr=ids.unsafe_ptr().bitcast[UInt8](), length=len(ids) * 4))


def _report(name: String, got: FloatPtr, want: List[Float32], n: Int) -> Float32:
    var max_err: Float32 = 0.0
    var max_ref: Float32 = 0.0
    var dot: Float64 = 0.0
    var ng: Float64 = 0.0
    var nw: Float64 = 0.0
    for i in range(n):
        var g = got[unsafe_offset=i]
        var w = want[i]
        max_err = max(max_err, abs(g - w))
        max_ref = max(max_ref, abs(w))
        dot += Float64(g) * Float64(w)
        ng += Float64(g) * Float64(g)
        nw += Float64(w) * Float64(w)
    var cos = dot / (sqrt(ng) * sqrt(nw) + 1e-30)
    print("   ", name, ": max|diff| =", max_err, " (max|ref| =", max_ref, ")  cosine =", cos)
    return max_err / max(max_ref, Float32(1e-6))


def main() raises:
    var args = argv()
    if len(args) < 3:
        print("usage: gemma4_audio_parity.mojo <mmproj.gguf> <reference_dir> [threads]")
        return
    var mmproj_path = String(args[1])
    var ref_dir = String(args[2])
    var threads = Int(String(args[3])) if len(args) > 3 else 0
    var text_path = String(args[4]) if len(args) > 4 else String("")
    var n_gen = Int(String(args[5])) if len(args) > 5 else 8

    var meta = List[Int]()
    with open(ref_dir + "/meta.txt", "r") as f:
        for tok in f.read().split():
            meta.append(Int(String(tok)))
    var n_frames = meta[1]
    var n_tok = meta[2]
    var d_text = meta[3]

    var pcm = _read_f32(ref_dir + "/pcm.bin")
    var mel_ref = _read_f32(ref_dir + "/mel.bin")   # [n_frames, 128]
    var emb_ref = _read_f32(ref_dir + "/emb.bin")   # [n_tok, d_text]
    var ok = True

    # 1. Front end
    print("1. Log-mel front end (", len(pcm), "samples )")
    var cache = Gemma4AudioFrontendCache()
    var chunks = gemma4_audio_preprocess(pcm, cache, threads)
    var n_mel = chunks[0].n_mel
    var n_len = chunks[0].n_len
    print("    mojo mel [", n_mel, "x", n_len, "] (n_len_org", chunks[0].n_len_org, ") | HF [", n_frames, "x 128 ]")
    var n_cmp = min(n_len, n_frames)
    var mel_mojo_t = List[Float32]()   # transpose Mojo [n_mel, n_len] -> [frame, mel]
    for t in range(n_cmp):
        for m in range(n_mel):
            mel_mojo_t.append(chunks[0].data[unsafe_offset=m * n_len + t])
    with open(ref_dir + "/mel_mojo.bin", "w") as fo:
        fo.write_bytes(Span(unsafe_ptr=mel_mojo_t.unsafe_ptr().bitcast[UInt8](), length=len(mel_mojo_t) * 4))
    var mel_ref_cut = List[Float32]()
    for t in range(n_cmp):
        for m in range(128):
            mel_ref_cut.append(mel_ref[t * 128 + m])
    var rel_mel = _report("mel (first " + String(n_cmp) + " frames)",
                          FloatPtr(unsafe_from_address=Int(mel_mojo_t.unsafe_ptr())), mel_ref_cut, n_cmp * 128)
    if n_len != n_frames:
        print("    WARNING: frame count differs (mojo", n_len, "vs HF", n_frames, ")")
    ok = ok and rel_mel < 1e-3

    # 2. Encoder on the HF mel (isolates the conformer / projector)
    var t_load = perf_counter_ns()
    var mm = gemma4_audio_load_mmproj(mmproj_path)
    print("2. mmproj loaded:", mm.config.n_layers, "layers, n_embd", mm.config.n_embd, ", proj_dim", mm.config.proj_dim,
          ", clamps", mm.clamp_count, "(", Float64(perf_counter_ns() - t_load) / 1e6, "ms )")
    var hf_mel = Gemma4AudioMel()
    hf_mel.resize(128, n_frames)
    hf_mel.n_len_org = n_frames
    for t in range(n_frames):
        for m in range(128):
            hf_mel.data[unsafe_offset=m * n_frames + t] = mel_ref[t * 128 + m]
    var emb = Gemma4AudioEmbeddings()
    var t0 = perf_counter_ns()
    _ = gemma4_audio_encode(mm, hf_mel, emb, threads)
    var enc_ms = Float64(perf_counter_ns() - t0) / 1e6
    print("    encoder(HF mel): [", emb.n_tokens, "x", emb.dim, "] vs HF [", n_tok, "x", d_text, "] in", enc_ms, "ms")
    if emb.n_tokens != n_tok or emb.dim != d_text:
        print("    SHAPE MISMATCH")
        ok = False
    else:
        var rel = _report("embeddings", emb.data, emb_ref, n_tok * d_text)
        ok = ok and rel < 1e-3

    # 3. Full Mojo path (Mojo mel -> encoder)
    var emb2 = Gemma4AudioEmbeddings()
    _ = gemma4_audio_encode(mm, chunks[0], emb2, threads)
    print("3. encoder(Mojo mel): [", emb2.n_tokens, "x", emb2.dim, "]")
    if emb2.n_tokens == n_tok and emb2.dim == d_text:
        var rel2 = _report("embeddings", emb2.data, emb_ref, n_tok * d_text)
        ok = ok and rel2 < 1e-3
    else:
        ok = False

    # 4. Decoder: prompt prefill with the audio embeddings + greedy generation
    if text_path.byte_length() > 0:
        var gctx = gemma4_audio_init_from_file(text_path, mmproj_path, 1024, threads)
        var params = Gemma4AudioTranscribeParams()
        params.max_new_tokens = n_gen
        params.stop_at_eos = False
        params.n_threads = threads
        var vocab_size = gctx.model[].config.vocab_size
        var pt = gemma4_audio_prompt_tokens(gctx.vocab, vocab_size, params)
        var t_dec = perf_counter_ns()
        _ = gemma4_audio_transcribe_chunk(gctx, hf_mel, params)
        print("4. decoder: prefix", len(pt.prefix), "+ audio", n_tok, "+ suffix", len(pt.suffix), "tokens; generated",
              len(gctx.last_tokens), "in", Float64(perf_counter_ns() - t_dec) / 1e6, "ms")
        var gen_s = String("    mojo greedy ids: ")
        for i in range(len(gctx.last_tokens)):
            gen_s += String(gctx.last_tokens[i]) + " "
        print(gen_s)
        _write_i32(ref_dir + "/prompt_prefix.bin", pt.prefix)
        _write_i32(ref_dir + "/prompt_suffix.bin", pt.suffix)
        _write_i32(ref_dir + "/gen_mojo.bin", gctx.last_tokens)
        with open(ref_dir + "/logits_mojo.bin", "w") as fo:
            fo.write_bytes(Span(unsafe_ptr=gctx.last_prefill_logits.unsafe_ptr().bitcast[UInt8](),
                                length=len(gctx.last_prefill_logits) * 4))
        print("    wrote prompt / generated ids / prefill logits to", ref_dir)

    emb.free()
    emb2.free()
    hf_mel.free()
    for i in range(len(chunks)):
        chunks[i].free()
    cache.free()
    mm.free()
    print("")
    print("GEMMA 4 AUDIO MATCHES HF ✓" if ok else "GEMMA 4 AUDIO DIFFERS FROM HF ✗")

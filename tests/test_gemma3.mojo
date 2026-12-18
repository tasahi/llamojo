""" Gemma 3 loader and tokenizer tests on Gemma 3 270M (instruct).

Needs `data/gemma-3-270m-it-Q8_0.gguf` (ggml-org/gemma-3-270m-it-GGUF) or `GEMMA3_GGUF`; the test is
skipped with a message when the file is missing. `data/gemma-3-270m-it-F16.gguf` (unsloth), when
present, is loaded too. Tokenizer cases come from `tests/fixtures/gemma3_tokenizer_cases.tsv`
(`GEMMA3_TOKENIZER_CASES` overrides it), written by `tools/gen_gemma3_tokenizer_cases.py` from the
Hugging Face `tokenizer.json`.
"""

from std.os import getenv
from std.os.path import exists
from std.math import sqrt
from std.collections import List, Span
from std.memory import Pointer
from std.memory.alloc import unsafe_alloc
from std.testing import assert_true, assert_equal, assert_almost_equal

from llamojo.llama import llama_model_p
from llamojo import (
    write_synthetic_gguf,
    llama_backend_init,
    llama_model_default_params,
    llama_context_default_params,
    llama_model_load_from_file,
    llama_model_free,
    llama_init_from_model,
    llama_free,
    llama_decode,
    llama_batch_get_one,
    llama_batch_free,
    llama_token,
    llama_vocab,
    llama_vocab_p,
    tokenize_text,
    llama_detokenize,
    llama_vocab_is_eog,
    GGMLType,
)


def _gguf_path() -> String:
    return getenv("GEMMA3_GGUF", "data/gemma-3-270m-it-Q8_0.gguf")


def _load(path: String) raises -> llama_model_p:
    var model = llama_model_load_from_file(path, llama_model_default_params())
    assert_true(Int(model) != 0, "load failed: " + path)
    return model


def _check_model(model: llama_model_p) raises:
    var cfg = model[].config
    assert_equal(cfg.arch, "gemma3")
    assert_equal(cfg.n_layers, 18)
    assert_equal(cfg.hidden_dim, 640)
    assert_equal(cfg.intermediate_dim, 2048)
    assert_equal(cfg.n_heads, 4)
    assert_equal(cfg.n_kv_heads, 1)
    assert_equal(cfg.head_dim, 256)
    assert_equal(cfg.vocab_size, 262144)
    assert_equal(cfg.sliding_window, 512)
    assert_equal(cfg.swa_period, 6)
    assert_almost_equal(cfg.rope_theta, 1000000.0)
    assert_almost_equal(cfg.rope_theta_swa, 10000.0)
    assert_almost_equal(cfg.norm_eps, 1e-6, atol=1e-12)
    assert_almost_equal(cfg.query_scale, 1.0 / 16.0)
    assert_almost_equal(cfg.embd_scale, sqrt(Float32(640.0)))
    assert_almost_equal(cfg.logit_softcap, 0.0)
    assert_true(cfg.is_tied_embeddings)
    assert_true(Int(model[].output_weight) == Int(model[].token_embd))
    assert_true(Int(model[].output_norm) != 0)

    # Hugging Face layer_types: global at 5, 11, 17.
    var n_global = 0
    for l in range(cfg.n_layers):
        ref lw = model[].layers[l]
        var want_swa = l % 6 != 5
        assert_equal(lw.g4_is_swa, want_swa, "layer " + String(l))
        assert_almost_equal(lw.g4_rope_theta, Float32(10000.0) if want_swa else Float32(1000000.0))
        assert_equal(lw.g4_n_heads, 4)
        assert_equal(lw.g4_n_kv_heads, 1)
        assert_equal(lw.g4_head_dim, 256)
        assert_equal(lw.g4_ffn_dim, 2048)
        assert_equal(lw.g4_n_rot, 256)
        assert_equal(lw.g4_kv_layer, l)
        assert_true(Int(lw.attn_norm) != 0 and Int(lw.ffn_norm) != 0)
        assert_true(Int(lw.attn_q_norm) != 0 and Int(lw.attn_k_norm) != 0)
        assert_true(Int(lw.post_attention_norm) != 0 and Int(lw.post_ffw_norm) != 0)
        assert_true(Int(lw.wq) != 0 and Int(lw.wk) != 0 and Int(lw.wv) != 0 and Int(lw.wo) != 0)
        assert_true(Int(lw.w_gate) != 0 and Int(lw.w_up) != 0 and Int(lw.w_down) != 0)
        assert_true(not lw.is_moe)
        if not want_swa:
            n_global += 1
    assert_equal(n_global, 3)


def test_loader() raises:
    print("Gemma 3 loader...")
    var path = _gguf_path()
    var model = _load(path)
    _check_model(model)
    assert_equal(model[].layers[0].dtype_q, GGMLType.Q8_0)
    # Norm weights already carry Gemma's (1 + w): llama.cpp's converter adds 1, so the forward pass
    # uses a plain RMSNorm. Checked against the HF safetensors (GGUF = HF + 1 exactly for layer 0's
    # attn_q_norm and attn_norm and for output_norm); here the mean is about 1.96 against HF's 0.96.
    var mean = Float64(0)
    for i in range(256):
        mean += Float64(model[].layers[0].attn_q_norm[unsafe_offset=i])
    print("  layer 0 attn_q_norm mean:", mean / 256)

    # The forward pass is not implemented: decoding must refuse instead of running the Llama path.
    var cparams = llama_context_default_params()
    cparams.n_ctx = 64
    cparams.n_batch = 16
    var ctx = llama_init_from_model(model, cparams)
    assert_true(Int(ctx) != 0)
    var toks = unsafe_alloc[llama_token](2)
    toks[unsafe_offset=0] = 2
    toks[unsafe_offset=1] = 9259
    var batch = llama_batch_get_one(toks, n_tokens=2)
    assert_equal(llama_decode(ctx, batch), -1)
    llama_batch_free(batch)
    toks.unsafe_free()
    llama_free(ctx)
    llama_model_free(model)

    var f16 = String("data/gemma-3-270m-it-F16.gguf")
    if exists(f16):
        var m16 = _load(f16)
        _check_model(m16)
        assert_equal(m16[].layers[0].dtype_q, GGMLType.F16)
        llama_model_free(m16)
        print("  F16 file checked too")
    print("  ✓ config, per-layer plan, tensor binding and decode guard")


def test_loader_rejects_bad_file() raises:
    print("Gemma 3 loader on a Llama-shaped file labelled gemma3...")
    var path = "/tmp/llamojo_gemma3_bad.gguf"
    write_synthetic_gguf(path, arch="gemma3", name="bad", hidden_dim=32, intermediate_dim=64,
                         n_heads=2, n_kv_heads=1, n_layers=2, vocab_size=16)
    var model = llama_model_load_from_file(path, llama_model_default_params())
    assert_true(Int(model) == 0, "a gemma3 file without Q/K and post norms must not load")
    print("  ✓ rejected")


def _hex_to_string(hex: StringSlice) -> String:
    var bytes = List[UInt8]()
    var p = hex.unsafe_ptr()
    var n = hex.byte_length()
    var i = 0
    while i + 1 < n:
        var hi = Int(p[unsafe_offset=i])
        var lo = Int(p[unsafe_offset=i + 1])
        hi = hi - 48 if hi <= 57 else hi - 87
        lo = lo - 48 if lo <= 57 else lo - 87
        bytes.append(UInt8(hi * 16 + lo))
        i += 2
    if len(bytes) == 0:
        return String("")
    return String(unsafe_from_utf8=Span(unsafe_ptr=bytes.unsafe_ptr(), length=len(bytes)))


def _parse_ids(s: StringSlice) -> List[llama_token]:
    var out = List[llama_token]()
    var p = s.unsafe_ptr()
    var cur = 0
    var have = False
    for i in range(s.byte_length()):
        var c = Int(p[unsafe_offset=i])
        if c >= 48 and c <= 57:
            cur = cur * 10 + (c - 48)
            have = True
        elif have:
            out.append(llama_token(cur))
            cur = 0
            have = False
    if have:
        out.append(llama_token(cur))
    return out^


def _ids_str(ids: List[llama_token]) -> String:
    var s = String("")
    for i in range(min(len(ids), 40)):
        s += String(ids[i]) + " "
    if len(ids) > 40:
        s += "..."
    return s


def test_tokenizer() raises:
    var cases_path = getenv("GEMMA3_TOKENIZER_CASES", "tests/fixtures/gemma3_tokenizer_cases.tsv")
    print("Gemma 3 tokenizer against Hugging Face (" + cases_path + ")...")
    var model = _load(_gguf_path())
    var vocab = unsafe_alloc[llama_vocab](1)
    vocab.unsafe_write(llama_vocab(model[].gguf))
    assert_equal(vocab[].bos_id, 2)
    assert_equal(vocab[].eos_id, 1)
    assert_equal(vocab[].eot_id, 106)
    assert_true(vocab[].add_bos and not vocab[].add_eos and not vocab[].add_space_prefix)
    assert_true(vocab[].split_user_defined)
    assert_true(llama_vocab_is_eog(vocab, 106) and llama_vocab_is_eog(vocab, 1))
    assert_true(not llama_vocab_is_eog(vocab, 105))

    var text: String
    with open(cases_path, "r") as f:
        text = f.read()
    var lines = text.split("\n")
    var n_cases = 0
    var n_bad = 0
    var n_detok = 0
    var n_detok_bad = 0
    var out_buf = unsafe_alloc[UInt8](1 << 20)
    for li in range(len(lines)):
        if lines[li].byte_length() == 0:
            continue
        var cols = lines[li].split("\t")
        assert_equal(len(cols), 5, "bad case line " + String(li + 1))
        var parse_special = cols[0] == "1"
        var add_special = cols[1] == "1"
        var case_text = _hex_to_string(cols[2])
        var want = _parse_ids(cols[3])
        var want_text = _hex_to_string(cols[4])
        var got = tokenize_text(vocab, case_text, add_special, parse_special)
        n_cases += 1
        var same = len(got) == len(want)
        if same:
            for k in range(len(got)):
                if got[k] != want[k]:
                    same = False
                    break
        if not same:
            n_bad += 1
            if n_bad <= 8:
                print("  MISMATCH line", li + 1, "parse_special", parse_special, repr(case_text))
                print("    hf     :", _ids_str(want))
                print("    llamojo:", _ids_str(got))
        # Detokenize Hugging Face's ids with special tokens kept; compare with its decode().
        n_detok += 1
        var tok_buf = unsafe_alloc[llama_token](max(len(want), 1))
        for k in range(len(want)):
            tok_buf[unsafe_offset=k] = want[k]
        var n_out = llama_detokenize(vocab, tok_buf, Int32(len(want)), out_buf, Int32(1 << 20), False, False)
        tok_buf.unsafe_free()
        var back = String(unsafe_from_utf8=Span(unsafe_ptr=out_buf, length=Int(max(n_out, 0))))
        if back != want_text:
            n_detok_bad += 1
            if n_detok_bad <= 5:
                print("  DETOK MISMATCH line", li + 1, repr(want_text), "->", repr(back))
    out_buf.unsafe_free()
    print("  cases:", n_cases, "id mismatches:", n_bad, " detokenized:", n_detok, "differ:", n_detok_bad)
    vocab.unsafe_deinit_pointee()
    vocab.unsafe_free()
    llama_model_free(model)
    assert_equal(n_bad, 0, "token ids differ from Hugging Face")
    assert_equal(n_detok_bad, 0, "detokenize differs from Hugging Face decode")
    print("  ✓ token ids and detokenized text match Hugging Face")


def main() raises:
    llama_backend_init()
    if not exists(_gguf_path()):
        print("SKIP test_gemma3: " + _gguf_path() + " not found (ggml-org/gemma-3-270m-it-GGUF)")
        return
    test_loader()
    test_loader_rejects_bad_file()
    test_tokenizer()
    print("All Gemma 3 loader and tokenizer tests passed")

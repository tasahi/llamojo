""" Gemma 3 loader and tokenizer tests on Gemma 3 270M (instruct).

Needs `data/gemma-3-270m-it-Q8_0.gguf` (ggml-org/gemma-3-270m-it-GGUF) or `GEMMA3_GGUF`; the test is
skipped with a message when the file is missing. `data/gemma-3-270m-it-F16.gguf` (unsloth), when
present, is loaded too. Tokenizer cases come from `tests/fixtures/gemma3_tokenizer_cases.tsv`
(`GEMMA3_TOKENIZER_CASES` overrides it), written by `tools/gen_gemma3_tokenizer_cases.py` from the
Hugging Face `tokenizer.json`.

The forward pass is checked against `tests/fixtures/gemma3_reference_logits.tsv`, written by
`tools/gemma3_reference_logits.py` (float64 NumPy, F16 weights). It covers a chat prompt and a
600-token text that goes past the 512-token sliding window, in the single-sequence and the
multi-sequence paths, plus a greedy-generation check.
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
    llama_batch_init,
    llama_batch_get_one,
    llama_batch_free,
    llama_get_logits_ith,
    llama_kv_cache_clear,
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

    llama_model_free(model)

    var f16 = String("data/gemma-3-270m-it-F16.gguf")
    if exists(f16):
        var m16 = _load(f16)
        _check_model(m16)
        assert_equal(m16[].layers[0].dtype_q, GGMLType.F16)
        llama_model_free(m16)
        print("  F16 file checked too")
    print("  ✓ config, per-layer plan and tensor binding")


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


struct RefRow(Copyable, Movable):
    """ Reference logits of one position: the top-20 and 64 fixed vocabulary entries."""
    var seq: Int
    var pos: Int
    var ids: List[Int]
    var logits: List[Float64]
    var top1: Int
    var top_gap: Float64  # top-1 minus top-2 logit

    def __init__(out self, seq: Int, pos: Int):
        self.seq = seq
        self.pos = pos
        self.ids = List[Int]()
        self.logits = List[Float64]()
        self.top1 = -1
        self.top_gap = 0.0


def _parse_pairs(col: StringSlice, mut row: RefRow, is_top: Bool) raises:
    var items = col.split(" ")
    for i in range(len(items)):
        var kv = items[i].split(":")
        row.ids.append(Int(kv[0]))
        row.logits.append(Float64(kv[1]))
        if is_top and i == 0:
            row.top1 = Int(kv[0])
        if is_top and i == 1:
            row.top_gap = row.logits[0] - Float64(kv[1])


def _load_reference(path: String, mut seqs: List[List[llama_token]], mut rows: List[RefRow]) raises:
    var text: String
    with open(path, "r") as f:
        text = f.read()
    var lines = text.split("\n")
    for li in range(len(lines)):
        if lines[li].byte_length() == 0:
            continue
        var cols = lines[li].split("\t")
        if cols[0] == "tokens":
            seqs.append(_parse_ids(cols[2]))
            continue
        var row = RefRow(Int(cols[0]), Int(cols[1]))
        _parse_pairs(cols[2], row, True)
        _parse_pairs(cols[3], row, False)
        rows.append(row^)


def _wanted(rows: List[RefRow], seq: Int, pos: Int) -> Int:
    """ Index of the reference row for (seq, pos), or -1."""
    for i in range(len(rows)):
        if rows[i].seq == seq and rows[i].pos == pos:
            return i
    return -1


struct ErrStats(Copyable, Movable):
    var max_err: Float64
    var n_checked: Int
    var argmax_bad: Int

    def __init__(out self):
        self.max_err = 0.0
        self.n_checked = 0
        self.argmax_bad = 0


def _check_row(row: RefRow, logits: Pointer[Float32, MutUntrackedOrigin], vocab: Int, mut st: ErrStats):
    for i in range(len(row.ids)):
        var e = abs(Float64(logits[unsafe_offset=row.ids[i]]) - row.logits[i])
        st.max_err = max(st.max_err, e)
    var best = 0
    for v in range(1, vocab):
        if logits[unsafe_offset=v] > logits[unsafe_offset=best]:
            best = v
    if best != row.top1 and row.top_gap > 1e-2:
        st.argmax_bad += 1
    st.n_checked += 1


comptime CHUNK = 64


def _decode_single(model: llama_model_p, seqs: List[List[llama_token]], rows: List[RefRow],
                   mut st: ErrStats) raises:
    """ Each sequence alone in a fresh cache, in chunks of up to CHUNK tokens (position-indexed path)."""
    var cparams = llama_context_default_params()
    cparams.n_ctx = 1024
    cparams.n_batch = CHUNK
    var ctx = llama_init_from_model(model, cparams)
    for s in range(len(seqs)):
        llama_kv_cache_clear(ctx)
        var n = len(seqs[s])
        var start = 0
        while start < n:
            var m = min(CHUNK, n - start)
            var batch = llama_batch_init(Int32(m), 0, 1)
            for t in range(m):
                batch.token[unsafe_offset=t] = seqs[s][start + t]
                batch.pos[unsafe_offset=t] = Int32(start + t)
                batch.logits[unsafe_offset=t] = Int8(1) if _wanted(rows, s, start + t) >= 0 else Int8(0)
            assert_equal(llama_decode(ctx, batch), 0)
            for t in range(m):
                var r = _wanted(rows, s, start + t)
                if r >= 0:
                    _check_row(rows[r], llama_get_logits_ith(ctx, Int32(t)), 262144, st)
            llama_batch_free(batch)
            start += m
    llama_free(ctx)


def _decode_multi(model: llama_model_p, seqs: List[List[llama_token]], rows: List[RefRow],
                  one_at_a_time: Bool, mut st: ErrStats,
                  mut saved: List[List[Float32]]) raises:
    """ Both sequences in one cache as seq ids 1 and 2 (slot path), interleaved in each batch.

    Each batch takes up to CHUNK / 2 next tokens of every unfinished sequence; with `one_at_a_time`
    every batch holds a single token. Logits at the reference positions are appended to `saved`.
    """
    var cparams = llama_context_default_params()
    cparams.n_ctx = 1024
    cparams.n_batch = CHUNK
    var ctx = llama_init_from_model(model, cparams)
    var done = List[Int]()
    for _ in range(len(seqs)):
        done.append(0)
    var total = 0
    for s in range(len(seqs)):
        total += len(seqs[s])
    var n_done = 0
    while n_done < total:
        var b_seq = List[Int]()
        var b_pos = List[Int]()
        var per = 1 if one_at_a_time else CHUNK // 2
        for s in range(len(seqs)):
            var k = 0
            while k < per and done[s] < len(seqs[s]):
                b_seq.append(s)
                b_pos.append(done[s])
                done[s] += 1
                k += 1
            if one_at_a_time and len(b_seq) > 0:
                break
        var m = len(b_seq)
        var batch = llama_batch_init(Int32(m), 0, 1)
        for t in range(m):
            batch.token[unsafe_offset=t] = seqs[b_seq[t]][b_pos[t]]
            batch.pos[unsafe_offset=t] = Int32(b_pos[t])
            batch.seq_id[unsafe_offset=t][unsafe_offset=0] = Int32(b_seq[t] + 1)
            batch.logits[unsafe_offset=t] = Int8(1) if _wanted(rows, b_seq[t], b_pos[t]) >= 0 else Int8(0)
        assert_equal(llama_decode(ctx, batch), 0)
        for t in range(m):
            var r = _wanted(rows, b_seq[t], b_pos[t])
            if r >= 0:
                var lg = llama_get_logits_ith(ctx, Int32(t))
                _check_row(rows[r], lg, 262144, st)
                var keep = List[Float32]()
                for i in range(len(rows[r].ids)):
                    keep.append(lg[unsafe_offset=rows[r].ids[i]])
                saved.append(keep^)
        llama_batch_free(batch)
        n_done += m
    llama_free(ctx)


def test_forward() raises:
    var f16 = String("data/gemma-3-270m-it-F16.gguf")
    if not exists(f16):
        print("SKIP Gemma 3 forward: " + f16 + " not found (unsloth/gemma-3-270m-it-GGUF)")
        return
    print("Gemma 3 forward pass against the float64 reference (F16 weights)...")
    var seqs = List[List[llama_token]]()
    var rows = List[RefRow]()
    _load_reference("tests/fixtures/gemma3_reference_logits.tsv", seqs, rows)
    assert_equal(len(seqs), 2)
    assert_equal(len(seqs[1]), 600)
    var model = _load(f16)
    var tol = 2e-3

    var st = ErrStats()
    _decode_single(model, seqs, rows, st)
    print("  single-sequence path:", st.n_checked, "positions, max |logit error|", st.max_err,
          " argmax differs:", st.argmax_bad)
    assert_equal(st.n_checked, len(rows))
    assert_true(st.max_err < tol, "single-sequence logits differ from the reference")
    assert_equal(st.argmax_bad, 0)

    var st_b = ErrStats()
    var saved_b = List[List[Float32]]()
    _decode_multi(model, seqs, rows, False, st_b, saved_b)
    print("  multi-sequence path (batched):", st_b.n_checked, "positions, max |logit error|", st_b.max_err,
          " argmax differs:", st_b.argmax_bad)
    assert_true(st_b.max_err < tol, "multi-sequence logits differ from the reference")
    assert_equal(st_b.argmax_bad, 0)

    var st_1 = ErrStats()
    var saved_1 = List[List[Float32]]()
    _decode_multi(model, seqs, rows, True, st_1, saved_1)
    # Same rows, possibly in a different order: compare by (seq, pos) through the reference order.
    var same = len(saved_b) == len(saved_1)
    var n_rows_cmp = 0
    if same:
        # Both runs visit each sequence's positions in increasing order; reorder by row index.
        var order_b = _visit_order(rows, seqs, False)
        var order_1 = _visit_order(rows, seqs, True)
        for i in range(len(order_b)):
            var j = -1
            for k in range(len(order_1)):
                if order_1[k] == order_b[i]:
                    j = k
            for e in range(len(saved_b[i])):
                if saved_b[i][e] != saved_1[j][e]:
                    same = False
            n_rows_cmp += 1
    print("  multi-sequence one token per batch vs batched: bit-identical =", same, "(", n_rows_cmp, "positions )")
    assert_true(same, "multi-sequence logits depend on the batch composition")
    llama_model_free(model)
    print("  ✓ logits match the reference in both paths; window positions 512+ included")


def _visit_order(rows: List[RefRow], seqs: List[List[llama_token]], one_at_a_time: Bool) -> List[Int]:
    """ Reference-row indices in the order `_decode_multi` reaches them."""
    var out = List[Int]()
    var done = List[Int]()
    for _ in range(len(seqs)):
        done.append(0)
    var left = 0
    for s in range(len(seqs)):
        left += len(seqs[s])
    while left > 0:
        var per = 1 if one_at_a_time else CHUNK // 2
        var took = False
        for s in range(len(seqs)):
            var k = 0
            while k < per and done[s] < len(seqs[s]):
                var r = _wanted(rows, s, done[s])
                if r >= 0:
                    out.append(r)
                done[s] += 1
                left -= 1
                k += 1
                took = True
            if one_at_a_time and took:
                break
    return out^


def test_generate() raises:
    """ Greedy decoding of the chat prompt, one token per step, stopping at <end_of_turn>."""
    print("Gemma 3 greedy generation (Q8_0)...")
    var model = _load(_gguf_path())
    var vocab = unsafe_alloc[llama_vocab](1)
    vocab.unsafe_write(llama_vocab(model[].gguf))
    var cparams = llama_context_default_params()
    cparams.n_ctx = 256
    cparams.n_batch = 64
    var ctx = llama_init_from_model(model, cparams)
    var prompts = List[String]()
    prompts.append("What is the capital of France?")
    prompts.append("¿Cuál es la capital de España?")
    var want = List[String]()
    want.append("Paris")
    want.append("Madrid")
    var out_buf = unsafe_alloc[UInt8](4096)
    for p in range(len(prompts)):
        llama_kv_cache_clear(ctx)
        var chat = "<start_of_turn>user\n" + prompts[p] + "<end_of_turn>\n<start_of_turn>model\n"
        var ids = tokenize_text(vocab, chat, True, True)
        var batch = llama_batch_init(Int32(len(ids)), 0, 1)
        for t in range(len(ids)):
            batch.token[unsafe_offset=t] = ids[t]
            batch.pos[unsafe_offset=t] = Int32(t)
            batch.logits[unsafe_offset=t] = Int8(1) if t == len(ids) - 1 else Int8(0)
        assert_equal(llama_decode(ctx, batch), 0)
        llama_batch_free(batch)
        var logit_idx = len(ids) - 1
        var gen = List[llama_token]()
        var pos = len(ids)
        for _ in range(24):
            var lg = llama_get_logits_ith(ctx, Int32(logit_idx))
            var best = 0
            for v in range(1, 262144):
                if lg[unsafe_offset=v] > lg[unsafe_offset=best]:
                    best = v
            if llama_vocab_is_eog(vocab, Int32(best)):
                break
            gen.append(Int32(best))
            var one = llama_batch_init(1, 0, 1)
            one.token[unsafe_offset=0] = Int32(best)
            one.pos[unsafe_offset=0] = Int32(pos)
            one.logits[unsafe_offset=0] = 1
            assert_equal(llama_decode(ctx, one), 0)
            llama_batch_free(one)
            pos += 1
            logit_idx = 0
        var tok_buf = unsafe_alloc[llama_token](max(len(gen), 1))
        for k in range(len(gen)):
            tok_buf[unsafe_offset=k] = gen[k]
        var n_out = llama_detokenize(vocab, tok_buf, Int32(len(gen)), out_buf, 4096, True, False)
        tok_buf.unsafe_free()
        var reply = String(unsafe_from_utf8=Span(unsafe_ptr=out_buf, length=Int(max(n_out, 0))))
        print("  " + prompts[p] + " ->", repr(reply))
        assert_true(want[p] in reply, "expected " + want[p])
    out_buf.unsafe_free()
    llama_free(ctx)
    vocab.unsafe_deinit_pointee()
    vocab.unsafe_free()
    llama_model_free(model)
    print("  ✓ sensible English and Spanish answers, stops at <end_of_turn>")


def main() raises:
    llama_backend_init()
    if not exists(_gguf_path()):
        print("SKIP test_gemma3: " + _gguf_path() + " not found (ggml-org/gemma-3-270m-it-GGUF)")
        return
    test_loader()
    test_loader_rejects_bad_file()
    test_tokenizer()
    test_forward()
    test_generate()
    print("All Gemma 3 tests passed")

""" Gemma 4 text decoder in the batched path: Hugging Face reference, forks, layer ranges.

The two fixtures are tiny random models from `tools/gemma4_text_reference.py --small [--student]`: one with
shared-KV layers and per-layer FFN widths as in E2B, one with the shape of Learn-Refine's student. Their sliding
window is 8 and the reference has 30 tokens.
"""

from std.collections import List
from std.memory import Pointer, unsafe_memcpy
from std.memory.alloc import unsafe_alloc
from std.testing import assert_equal, assert_true

from llamojo import (
    llama_backend_init, llama_batch_free, llama_batch_init, llama_context_default_params, llama_decode,
    llama_decode_layers, llama_free, llama_get_logits_ith, llama_init_from_model, llama_kv_cache_clear,
    llama_kv_cache_seq_cp, llama_kv_cache_seq_rm, llama_model_default_params, llama_model_free,
    llama_model_load_from_file, llama_state_get_data, llama_state_get_size,
)
from llamojo.backend import dense_batch_supported, forward_gemma4_single_token, forward_gemma4_single_embd
from llamojo.llama import llama_context_p, llama_model_p
from llamojo.types import llama_batch

comptime FloatPtr = Pointer[Float32, MutUntrackedOrigin]


struct Fixture(Movable):
    var model: llama_model_p
    var ids: List[Int32]
    var logits: List[Float32]   # [n, vocab]
    var hidden: List[Float32]   # [n_layers, n, dim]
    var n: Int
    var dim: Int
    var vocab: Int
    var n_layers: Int

    def __init__(out self, name: String) raises:
        var folder = "tests/fixtures/" + name + "/"
        self.model = llama_model_load_from_file(folder + "tiny.gguf", llama_model_default_params())
        assert_true(Int(self.model) != 0, "cannot load " + name)
        self.ids = List[Int32]()
        var raw = _read(folder + "ids.bin")
        for i in range(len(raw) // 4):
            self.ids.append(raw.unsafe_ptr().unsafe_bitcast[Int32]()[unsafe_offset=i])
        self.logits = _read_f32(folder + "logits.bin")
        self.hidden = _read_f32(folder + "hidden.bin")
        self.n = len(self.ids)
        self.dim = self.model[].config.hidden_dim
        self.vocab = self.model[].config.vocab_size
        self.n_layers = self.model[].config.n_layers
        assert_equal(len(self.logits), self.n * self.vocab)
        assert_equal(len(self.hidden), self.n_layers * self.n * self.dim)
        assert_true(dense_batch_supported(self.model[].layers.unsafe_ptr(), self.n_layers, True), "not in the batched path")

    def context(self, threads: Int = 2) -> llama_context_p:
        var p = llama_context_default_params()
        p.n_ctx = 96
        p.n_batch = 96
        p.n_threads = Int32(threads)
        return llama_init_from_model(self.model, p)


def _read(path: String) raises -> List[UInt8]:
    with open(path, "r") as f:
        return f.read_bytes()


def _read_f32(path: String) raises -> List[Float32]:
    var raw = _read(path)
    var out = List[Float32]()
    for i in range(len(raw) // 4):
        out.append(raw.unsafe_ptr().unsafe_bitcast[Float32]()[unsafe_offset=i])
    return out^


def _batch(ids: List[Int32], first: Int, n: Int, seq: Int = 0) -> llama_batch:
    """ Tokens `ids[first:first + n]` at positions `first...` of sequence `seq`, all with logits."""
    var b = llama_batch_init(Int32(n), 0, 1)
    for i in range(n):
        b.token[unsafe_offset=i] = ids[first + i]
        b.pos[unsafe_offset=i] = Int32(first + i)
        b.seq_id[unsafe_offset=i][unsafe_offset=0] = Int32(seq)
        b.logits[unsafe_offset=i] = 1
    return b^


def _worst(got: FloatPtr, want: List[Float32], at: Int, n: Int) -> Float32:
    """ Largest difference, relative to the largest reference value when that is above 1 (layer outputs reach 16)."""
    var worst: Float32 = 0
    var top: Float32 = 1
    for i in range(n):
        var d = abs(got[unsafe_offset=i] - want[at + i])
        worst = max(worst, d if d == d else Float32(1e30))
        top = max(top, abs(want[at + i]))
    return worst / top


def _same(a: FloatPtr, b: FloatPtr, n: Int) -> Bool:
    for i in range(n):
        if a[unsafe_offset=i] != b[unsafe_offset=i]:
            return False
    return True


def _decode_all(f: Fixture, ctx: llama_context_p, ids: List[Int32], chunk: Int, seq: Int, dst: FloatPtr) raises:
    """ Logits of every token of `ids`, decoded in batches of `chunk` tokens."""
    var i = 0
    while i < len(ids):
        var n = min(chunk, len(ids) - i)
        var b = _batch(ids, i, n, seq)
        assert_equal(llama_decode(ctx, b), 0)
        unsafe_memcpy(dest=dst.unsafe_offset(i * f.vocab), src=llama_get_logits_ith(ctx, 0), count=n * f.vocab)
        llama_batch_free(b)
        i += n


def test_hugging_face(f: Fixture) raises:
    """ Logits for every batch size, number of threads and kind of cache; then every layer output."""
    var got = unsafe_alloc[Float32](f.n * f.vocab)
    var worst: Float32 = 0
    for threads in [1, 2]:
        for chunk in [1, 7, 30]:
            for seq in [0, 3]:
                var ctx = f.context(threads)
                _decode_all(f, ctx, f.ids, chunk, seq, got)
                worst = max(worst, _worst(got, f.logits, 0, f.n * f.vocab))
                llama_free(ctx)
    got.unsafe_free()
    assert_true(worst < 1e-4, "logits differ from Hugging Face by " + String(worst))

    var ctx = f.context()
    var b = _batch(f.ids, 0, f.n)
    var all = List[Int]()
    for l in range(f.n_layers - 1, -1, -1):
        all.append(l)
    var taps = unsafe_alloc[Float32](f.n_layers * f.n * f.dim)
    assert_equal(llama_decode_layers(ctx, b, 0, f.n_layers, capture=all, captured=taps), 0)
    var worst_h: Float32 = 0
    for i in range(f.n_layers):
        worst_h = max(worst_h, _worst(taps.unsafe_offset(i * f.n * f.dim), f.hidden, all[i] * f.n * f.dim, f.n * f.dim))
    assert_true(worst_h < 1e-4, "layer outputs differ from Hugging Face by " + String(worst_h))
    assert_true(_worst(llama_get_logits_ith(ctx, 0), f.logits, 0, f.n * f.vocab) < 1e-4)
    taps.unsafe_free()
    llama_batch_free(b)
    llama_free(ctx)
    print("  ✓ Hugging Face: logits within", worst, ", layer outputs within", worst_h)


def test_one_token_path(f: Fixture) raises:
    """ Same hidden states as `forward_gemma4_single_token`, for tokens and for embeddings passed in the batch."""
    for use_embd in [False, True]:
        var old = f.context()
        var new = f.context()
        var b = _batch(f.ids, 0, f.n)
        if use_embd:
            b.embd = unsafe_alloc[Float32](f.n * f.dim)
            for i in range(f.n * f.dim):
                b.embd[unsafe_offset=i] = f.hidden[i]
        var hidden = unsafe_alloc[Float32](f.n * f.dim)
        assert_equal(llama_decode_layers(new, b, 0, f.n_layers, hidden), 0)
        var worst: Float32 = 0
        ref m = f.model[]
        ref c = old[]
        for t in range(f.n):
            if use_embd:
                forward_gemma4_single_embd(
                    b.embd.unsafe_offset(t * f.dim), t, m.config, m.token_embd, m.token_embd_type,
                    m.per_layer_token_embd, m.per_layer_token_embd_type, m.per_layer_model_proj,
                    m.per_layer_model_proj_type, m.per_layer_proj_norm, m.layers.unsafe_ptr(), c.kv_cache.k_f32,
                    c.kv_cache.v_f32, c.max_ctx, c.x, c.xb, c.xb2, c.hb, c.hb2, c.q, c.k_buf, c.v_buf, c.att_buf,
                    c.ple_buf, c.ple_tok_buf, c.ple_proj_buf, c.gate_buf, c.proj_buf,
                )
            else:
                forward_gemma4_single_token(
                    f.ids[t], t, m.config, m.token_embd, m.token_embd_type,
                    m.per_layer_token_embd, m.per_layer_token_embd_type, m.per_layer_model_proj,
                    m.per_layer_model_proj_type, m.per_layer_proj_norm, m.layers.unsafe_ptr(), c.kv_cache.k_f32,
                    c.kv_cache.v_f32, c.max_ctx, c.x, c.xb, c.xb2, c.hb, c.hb2, c.q, c.k_buf, c.v_buf, c.att_buf,
                    c.ple_buf, c.ple_tok_buf, c.ple_proj_buf, c.gate_buf, c.proj_buf,
                )
            for i in range(f.dim):
                var d = abs(c.x[unsafe_offset=i] - hidden[unsafe_offset=t * f.dim + i])
                worst = max(worst, d if d == d else Float32(1e30))
        assert_true(worst < 1e-4, "hidden states differ from the one-token path by " + String(worst))
        hidden.unsafe_free()
        llama_batch_free(b)
        llama_free(old)
        llama_free(new)
    print("  ✓ same as the one-token path, for tokens and embeddings")


def test_forks(f: Fixture) raises:
    """ Three sequences that share a prefix and continue interleaved give the bits of three separate ones, also
    when their slots are not in order of position."""
    var prefix = 11
    var ids = List[List[Int32]]()
    for s in range(3):
        var one = f.ids.copy()
        for i in range(prefix, f.n):
            one[i] = Int32((Int(f.ids[i]) * (s + 1) + s * 7) % f.vocab)
        ids.append(one^)
    var want = List[FloatPtr]()
    for s in range(3):
        var ctx = f.context()
        want.append(unsafe_alloc[Float32](f.n * f.vocab))
        _decode_all(f, ctx, ids[s], 30, 5, want[s])
        llama_free(ctx)

    for scrambled in [False, True]:
        var ctx = f.context()
        if scrambled:  # free every second slot of another sequence, so that later tokens get slots before earlier ones
            var other = _batch(f.ids, 0, 20, 9)
            assert_equal(llama_decode(ctx, other), 0)
            llama_batch_free(other)
        var b = _batch(ids[0], 0, prefix, 0)
        assert_equal(llama_decode(ctx, b), 0)
        llama_batch_free(b)
        llama_kv_cache_seq_cp(ctx, 0, 1, -1, -1)
        llama_kv_cache_seq_cp(ctx, 0, 2, -1, -1)
        var i = prefix
        while i < f.n:
            if scrambled and i < prefix + 10:
                _ = llama_kv_cache_seq_rm(ctx, 9, Int32(19 - (i - prefix)), Int32(20 - (i - prefix)))
            var mixed = llama_batch_init(3, 0, 1)
            for s in range(3):
                mixed.token[unsafe_offset=s] = ids[s][i]
                mixed.pos[unsafe_offset=s] = Int32(i)
                mixed.seq_id[unsafe_offset=s][unsafe_offset=0] = Int32(s)
                mixed.logits[unsafe_offset=s] = 1
            assert_equal(llama_decode(ctx, mixed), 0)
            for s in range(3):
                assert_true(
                    _same(llama_get_logits_ith(ctx, Int32(s)), want[s].unsafe_offset(i * f.vocab), f.vocab),
                    "fork " + String(s) + " differs at position " + String(i) + (" (scrambled slots)" if scrambled else ""),
                )
            llama_batch_free(mixed)
            i += 1
        llama_free(ctx)
    for s in range(3):
        want[s].unsafe_free()
    print("  ✓ forks are bit-identical to separate sequences")


def test_large_batch(f: Fixture) raises:
    """ Ninety tokens of three sequences in one batch (more than one group of 32): logits, hidden states and
    captures land in the right rows, also when the run is split after layer 2. Slots freed by
    an incomplete sequence can be used again."""
    var ctx = f.context()
    var total = 3 * f.n
    var b = llama_batch_init(Int32(total), 0, 1)
    for i in range(total):
        b.token[unsafe_offset=i] = f.ids[i // 3]
        b.pos[unsafe_offset=i] = Int32(i // 3)
        b.seq_id[unsafe_offset=i][unsafe_offset=0] = Int32(i % 3)
        b.logits[unsafe_offset=i] = 1
    var hidden = unsafe_alloc[Float32](total * f.dim)
    var taps = unsafe_alloc[Float32](2 * total * f.dim)
    for split in [False, True]:
        llama_kv_cache_clear(ctx)
        if split:
            assert_equal(llama_decode_layers(ctx, b, 0, 2, hidden, [1, 0], taps), 0)
        else:
            assert_equal(llama_decode_layers(ctx, b, 0, f.n_layers, hidden, [1, 0], taps), 0)
        for i in range(total):
            for k in range(2):
                var got = taps.unsafe_offset((k * total + i) * f.dim)
                assert_true(_worst(got, f.hidden, ((1 - k) * f.n + i // 3) * f.dim, f.dim) < 1e-4, "capture")
        if split:
            assert_equal(llama_decode_layers(ctx, b, 2, f.n_layers, hidden), 0)
        for i in range(total):
            var at = (f.n_layers - 1) * f.n + i // 3
            assert_true(_worst(hidden.unsafe_offset(i * f.dim), f.hidden, at * f.dim, f.dim) < 1e-4, "hidden state")
            assert_true(_worst(llama_get_logits_ith(ctx, Int32(i)), f.logits, i // 3 * f.vocab, f.vocab) < 1e-4, "logits")
    hidden.unsafe_free()
    taps.unsafe_free()
    llama_batch_free(b)

    # One sequence's tokens ran through one layer only; after removing them, other tokens reuse the slots
    llama_kv_cache_clear(ctx)
    var part = _batch(f.ids, 0, 20, 8)
    assert_equal(llama_decode_layers(ctx, part, 0, 1), 0)
    _ = llama_kv_cache_seq_rm(ctx, 8, -1, -1)
    var again = _batch(f.ids, 0, 20, 2)
    assert_equal(llama_decode(ctx, again), 0)
    assert_true(_worst(llama_get_logits_ith(ctx, 0), f.logits, 0, 20 * f.vocab) < 1e-4, "reused slots")
    llama_batch_free(part)
    llama_batch_free(again)
    llama_free(ctx)
    print("  ✓ batches of more than 32 tokens, reused slots")


def test_layer_ranges(f: Fixture) raises:
    """ Stopping after layer k and continuing later gives the same bits, for every k; what the cache cannot
    support is refused."""
    var full = f.context()
    var want = unsafe_alloc[Float32](f.n * f.vocab)
    var want_seq = unsafe_alloc[Float32](f.n * f.vocab)
    _decode_all(f, full, f.ids, 30, 0, want)
    llama_kv_cache_clear(full)
    _decode_all(f, full, f.ids, 30, 4, want_seq)
    var hidden = unsafe_alloc[Float32](f.n * f.dim)
    var tap = unsafe_alloc[Float32](f.n * f.dim)
    for seq in [0, 4]:
        for k in range(1, f.n_layers):
            var ctx = f.context()
            # Two chunks, each first through the early layers and then through the rest
            for part in [0, 1]:
                var first = part * 16
                var n = 16 if part == 0 else f.n - 16
                var b = _batch(f.ids, first, n, seq)
                assert_equal(llama_decode_layers(ctx, b, 0, k, hidden), 0)
                assert_true(_worst(hidden, f.hidden, ((k - 1) * f.n + first) * f.dim, n * f.dim) < 1e-4, "early output")
                var state = unsafe_alloc[UInt8](Int(llama_state_get_size(ctx)))
                assert_equal(llama_state_get_data(ctx, state, llama_state_get_size(ctx)), 0, "saved a partial state")
                state.unsafe_free()
                assert_equal(llama_decode_layers(ctx, b, k, f.n_layers, hidden, [k], tap), 0)
                assert_true(_worst(tap, f.hidden, (k * f.n + first) * f.dim, n * f.dim) < 1e-4, "capture after resuming")
                assert_true(
                    _same(llama_get_logits_ith(ctx, 0), (want if seq == 0 else want_seq).unsafe_offset(first * f.vocab), n * f.vocab),
                    "logits change when layer " + String(k) + " starts separately",
                )
                llama_batch_free(b)
            llama_free(ctx)

    # Refusals. `half` has been through two layers only.
    var ctx = f.context()
    var half = _batch(f.ids, 0, 8)
    var next = _batch(f.ids, 8, 4)
    var other = _batch(f.ids, 0, 4, 2)
    assert_equal(llama_decode_layers(ctx, half, 2, f.n_layers, hidden), -1, "nothing decoded yet")
    assert_equal(llama_decode_layers(ctx, half, 0, 2, hidden), 0)
    assert_equal(llama_decode_layers(ctx, half, 3, f.n_layers, hidden), -1, "layer 2 is missing")
    assert_equal(llama_decode(ctx, next), -1, "earlier tokens are incomplete")
    assert_equal(llama_decode_layers(ctx, next, 0, 2, tap), 0, "the first two layers are enough here")
    assert_equal(llama_decode_layers(ctx, next, 2, f.n_layers, tap), -1, "earlier tokens first")
    assert_equal(llama_decode(ctx, other), 0, "another sequence is not affected")
    assert_equal(llama_decode_layers(ctx, half, 2, f.n_layers, hidden), 0)
    assert_equal(llama_decode_layers(ctx, next, 2, f.n_layers, tap), 0)
    assert_true(_same(llama_get_logits_ith(ctx, 0), want_seq.unsafe_offset(8 * f.vocab), 4 * f.vocab), "after completing them")
    assert_equal(llama_decode_layers(ctx, next, 2, f.n_layers), -1, "no hidden states given")
    assert_equal(llama_decode_layers(ctx, next, 2, 2, tap), -1)
    assert_equal(llama_decode_layers(ctx, next, 0, f.n_layers + 1, tap), -1)
    assert_equal(llama_decode_layers(ctx, next, 0, 2, capture=[2], captured=tap), -1, "layer 2 does not run")
    llama_batch_free(half)
    llama_batch_free(next)
    llama_batch_free(other)
    llama_free(ctx)
    llama_free(full)
    want.unsafe_free()
    want_seq.unsafe_free()
    hidden.unsafe_free()
    tap.unsafe_free()
    print("  ✓ layer ranges: same bits for every split, incomplete caches refused")


def main() raises:
    llama_backend_init()
    for name in ["gemma4_tiny", "gemma4_tiny_student"]:
        print("Gemma 4 batched path,", name)
        var f = Fixture(String(name))
        test_hugging_face(f)
        test_one_token_path(f)
        test_forks(f)
        test_large_batch(f)
        test_layer_ranges(f)
        llama_model_free(f.model)
    print("All Gemma 4 batch tests passed ✓")

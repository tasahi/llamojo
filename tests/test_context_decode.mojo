""" Unit tests for Phase 3: KV Cache, PageTable, llama_batch, context, and multi-layer llama_decode."""

from std.testing import assert_true, assert_equal, assert_almost_equal
from std.memory import Pointer
from std.memory.alloc import unsafe_alloc

from llamojo.llama import llama_model_p, llama_context_p
from llamojo import (
    ModelConfig,
    LayerWeights,
    llama_model_from_memory,
    llama_state_get_size,
    llama_state_get_data,
    llama_state_set_data,
    null_ptr,
    GGMLType,
    llama_backend_init,
    llama_backend_free,
    llama_model_default_params,
    llama_context_default_params,
    llama_model_load_from_file,
    llama_model_free,
    llama_init_from_model,
    llama_free,
    llama_batch_init,
    llama_batch_get_one,
    llama_batch_free,
    llama_decode,
    llama_decode_layers,
    llama_get_logits,
    llama_get_logits_ith,
    llama_get_embeddings,
    llama_kv_cache_clear,
    llama_kv_cache_seq_rm,
    llama_kv_cache_seq_cp,
    llama_kv_cache_seq_add,
    llama_kv_cache_seq_keep,
    PageTable,
    LlamaKVCache,
    write_synthetic_gguf,
    llama_token,
)

def test_pagetable_allocation() raises:
    print("Testing PagedAttention PageTable block allocation...")
    var pt = PageTable(max_pages=8, page_size=16, n_layers=2, n_kv_heads=2, head_dim=16)
    assert_equal(pt.free_count, 8)

    var p0 = pt.alloc_page()
    var p1 = pt.alloc_page()
    assert_true(p0 >= 0 and p1 >= 0 and p0 != p1)
    assert_equal(pt.free_count, 6)

    pt.map_logical(logical_page=0, physical_page=p0)
    pt.map_logical(logical_page=1, physical_page=p1)
    assert_equal(Int(pt.logical_map[unsafe_offset=0]), p0)
    assert_equal(Int(pt.logical_map[unsafe_offset=1]), p1)

    pt.free_page(p0)
    assert_equal(pt.free_count, 7)
    pt.deinit_storage()
    print("  ✓ PageTable allocation passed")

def test_kv_cache_seq_ops() raises:
    print("Testing LlamaKVCache cell metadata and seq_* manipulation...")
    var kv = LlamaKVCache(max_ctx=32, n_layers=2, n_kv_heads=2, head_dim=16, type_k=GGMLType.F16, type_v=GGMLType.F16)
    var k_in = unsafe_alloc[Float32](32)
    var v_in = unsafe_alloc[Float32](32)
    for i in range(32):
        k_in[unsafe_offset=i] = 1.0
        v_in[unsafe_offset=i] = 2.0

    # Write tokens for sequence 0 (pos 0, 1, 2)
    kv.write_kv(layer=0, slot=0, k_in=k_in, v_in=v_in, pos=0, seq_id=0)
    kv.write_kv(layer=0, slot=1, k_in=k_in, v_in=v_in, pos=1, seq_id=0)
    kv.write_kv(layer=0, slot=2, k_in=k_in, v_in=v_in, pos=2, seq_id=0)

    # Write tokens for sequence 1 (pos 0, 1)
    kv.write_kv(layer=0, slot=3, k_in=k_in, v_in=v_in, pos=0, seq_id=1)
    kv.write_kv(layer=0, slot=4, k_in=k_in, v_in=v_in, pos=1, seq_id=1)

    assert_equal(kv.cells[unsafe_offset=0].pos, 0)
    assert_equal(kv.cells[unsafe_offset=0].seq_id, 0)
    assert_equal(kv.cells[unsafe_offset=3].seq_id, 1)

    # Shift positions in sequence 0 by +5: seq_add
    kv.seq_add(seq_id=0, p0=0, p1=3, delta=5)
    assert_equal(kv.cells[unsafe_offset=0].pos, 5)
    assert_equal(kv.cells[unsafe_offset=1].pos, 6)

    # Remove sequence 1: seq_rm
    var removed = kv.seq_rm(seq_id=1, p0=-1, p1=-1)
    assert_true(removed)
    assert_equal(kv.cells[unsafe_offset=3].seq_id, -1)

    # Clear all slots: clear
    kv.clear()
    assert_equal(kv.cells[unsafe_offset=0].seq_id, -1)

    k_in.unsafe_free()
    v_in.unsafe_free()
    kv.deinit_storage()
    print("  ✓ LlamaKVCache seq operations passed")

    # Test Gemma 4 shared KV layer reuse and SWA sliding window attention
    print("Testing Gemma 4 Shared KV Cache layer mapping & SWA attention...")
    var kv_gemma = LlamaKVCache(
        max_ctx=32,
        n_layers=35,
        n_kv_heads=1,
        head_dim=256,
        type_k=GGMLType.F16,
        type_v=GGMLType.F16,
        shared_kv_layers=20,
    )
    assert_equal(kv_gemma.n_layer_kv, 15)
    assert_true(kv_gemma.has_own_kv(0))
    assert_true(kv_gemma.has_own_kv(14))
    assert_true(not kv_gemma.has_own_kv(15))
    assert_true(not kv_gemma.has_own_kv(34))

    # Test reuse mapping
    # SWA layers >= 15 reuse layer 13
    assert_equal(kv_gemma.get_reused_layer(15, is_swa=True), 13)
    assert_equal(kv_gemma.get_reused_layer(20, is_swa=True), 13)
    # Global layers >= 15 reuse layer 14
    assert_equal(kv_gemma.get_reused_layer(19, is_swa=False), 14)
    assert_equal(kv_gemma.get_reused_layer(34, is_swa=False), 14)

    kv_gemma.deinit_storage()
    print("  ✓ Gemma 4 Shared KV Cache mapping passed")

def test_batch_lifecycle() raises:
    print("Testing llama_batch allocation, views, and free...")
    var batch = llama_batch_init(n_tokens=4, embd=0, n_seq_max=1)
    assert_equal(batch.n_tokens, 4)
    batch.token[unsafe_offset=0] = 10
    batch.token[unsafe_offset=1] = 20
    assert_equal(batch.logits[unsafe_offset=3], 1)
    llama_batch_free(batch)
    assert_equal(batch.n_tokens, 0)

    # Test llama_batch_get_one
    var tokens = unsafe_alloc[llama_token](3)
    tokens[unsafe_offset=0] = 101
    tokens[unsafe_offset=1] = 102
    tokens[unsafe_offset=2] = 103
    var b_one = llama_batch_get_one(tokens, n_tokens=3)
    assert_equal(b_one.n_tokens, 3)
    assert_equal(b_one.token[unsafe_offset=0], 101)
    assert_equal(b_one.pos[unsafe_offset=1], 1)
    assert_equal(b_one.logits[unsafe_offset=2], 1)

    llama_batch_free(b_one)
    tokens.unsafe_free()
    print("  ✓ llama_batch lifecycle passed")

def test_full_decode_pipeline() raises:
    print("Testing full llama_init_from_model, llama_decode forward pass, and logits extraction...")
    var test_path = "/tmp/llamojo_phase3_test.gguf"
    write_synthetic_gguf(
        test_path,
        arch="llama",
        name="phase3-model",
        hidden_dim=32,
        intermediate_dim=64,
        n_heads=2,
        n_kv_heads=1,
        n_layers=2,
        vocab_size=16,
    )

    llama_backend_init()
    var mparams = llama_model_default_params()
    var model = llama_model_load_from_file(test_path, mparams)
    assert_true(Int(model) != 0)

    var cparams = llama_context_default_params()
    cparams.n_ctx = 64
    cparams.n_batch = 16
    cparams.embeddings = True

    var ctx = llama_init_from_model(model, cparams)
    assert_true(Int(ctx) != 0)

    # Create batch with 2 tokens: [tok_0, tok_1]
    var tokens = unsafe_alloc[llama_token](2)
    tokens[unsafe_offset=0] = 1
    tokens[unsafe_offset=1] = 2
    var batch = llama_batch_get_one(tokens, n_tokens=2)

    # Run transformer decode
    var status = llama_decode(ctx, batch)
    assert_equal(status, 0)

    # Verify logits buffer produced for the tokens
    var logits_0 = llama_get_logits_ith(ctx, 0)
    var logits_1 = llama_get_logits_ith(ctx, 1)
    assert_true(Int(logits_0) != 0)
    assert_true(Int(logits_1) != 0)

    # Check that final token produced non-zero logits across vocab
    var has_nonzero = False
    for v in range(16):
        if logits_1[unsafe_offset=v] != 0.0:
            has_nonzero = True
            break
    assert_true(has_nonzero)

    # Test embeddings output
    var embd = llama_get_embeddings(ctx)
    assert_true(Int(embd) != 0)

    # Test KV cache manipulation on live context
    llama_kv_cache_clear(ctx)
    assert_equal(ctx[].kv_cache.cells[unsafe_offset=0].seq_id, -1)

    llama_batch_free(batch)
    tokens.unsafe_free()
    llama_free(ctx)
    llama_model_free(model)
    llama_backend_free()
    print("  ✓ Full decode pipeline passed")

def test_prefix_shared_multi_seq_kv_cache() raises:
    from llamojo import (
        ModelConfig,
        LayerWeights,
        llama_model_from_memory,
        llama_kv_cache_seq_cp,
        llama_kv_cache_prefix_restore,
        null_ptr,
    )
    print("Testing prefix-shared multi-sequence KV cache (seq_cp + isolated rollouts)...")

    var dim = 16
    var ff = 32
    var kv_dim = 8
    var vocab_size = 8

    var cfg = ModelConfig()
    cfg.arch = "llama"
    cfg.hidden_dim = dim
    cfg.intermediate_dim = ff
    cfg.n_heads = 2
    cfg.n_kv_heads = 1
    cfg.head_dim = 8
    cfg.n_layers = 1
    cfg.vocab_size = vocab_size
    cfg.max_seq_len = 32
    cfg.rope_theta = 100000.0
    cfg.rope_type = 2

    var embd = unsafe_alloc[Float32](vocab_size * dim)
    for i in range(vocab_size * dim):
        embd[unsafe_offset=i] = Float32((i % 7) - 3) * 0.05
    var norm = unsafe_alloc[Float32](dim)
    for i in range(dim):
        norm[unsafe_offset=i] = 1.0
    var wq = unsafe_alloc[Float32](dim * dim)
    var wk = unsafe_alloc[Float32](kv_dim * dim)
    var wv = unsafe_alloc[Float32](kv_dim * dim)
    var wo = unsafe_alloc[Float32](dim * dim)
    var wg = unsafe_alloc[Float32](ff * dim)
    var wu = unsafe_alloc[Float32](ff * dim)
    var wd = unsafe_alloc[Float32](dim * ff)
    for i in range(dim * dim):
        wq[unsafe_offset=i] = 0.02
        wo[unsafe_offset=i] = 0.02
    for i in range(kv_dim * dim):
        wk[unsafe_offset=i] = 0.02
        wv[unsafe_offset=i] = 0.02
    for i in range(ff * dim):
        wg[unsafe_offset=i] = 0.02
        wu[unsafe_offset=i] = 0.02
        wd[unsafe_offset=i] = 0.02

    var layers = List[LayerWeights]()
    var lw = LayerWeights()
    lw.attn_norm = norm
    lw.ffn_norm = norm
    lw.wq = wq.unsafe_bitcast[UInt8]()
    lw.wk = wk.unsafe_bitcast[UInt8]()
    lw.wv = wv.unsafe_bitcast[UInt8]()
    lw.wo = wo.unsafe_bitcast[UInt8]()
    lw.w_gate = wg.unsafe_bitcast[UInt8]()
    lw.w_up = wu.unsafe_bitcast[UInt8]()
    lw.w_down = wd.unsafe_bitcast[UInt8]()
    layers.append(lw^)

    var model = llama_model_from_memory(cfg^, embd, norm, null_ptr[Float32](), layers^)
    var cparams = llama_context_default_params()
    cparams.n_ctx = 32
    cparams.n_batch = 16
    cparams.n_threads = 1

    # 1. Shared-prefix context: prefill [1, 2] on seq 0, fork to seq 1 and seq 2
    var ctx = llama_init_from_model(model, cparams)
    var p_toks = unsafe_alloc[llama_token](2)
    p_toks[unsafe_offset=0] = 1
    p_toks[unsafe_offset=1] = 2
    var p_batch = llama_batch_get_one(p_toks, 2)
    assert_equal(llama_decode(ctx, p_batch), 0)
    llama_kv_cache_seq_cp(ctx, 0, 1, 0, 2)
    llama_kv_cache_seq_cp(ctx, 0, 2, 0, 2)

    var s1_batch = llama_batch_init(1, 0, 1)
    s1_batch.token[unsafe_offset=0] = 3
    s1_batch.pos[unsafe_offset=0] = 2
    s1_batch.seq_id[unsafe_offset=0][unsafe_offset=0] = 1
    s1_batch.logits[unsafe_offset=0] = 1
    assert_equal(llama_decode(ctx, s1_batch), 0)
    var l1 = unsafe_alloc[Float32](vocab_size)
    var p_l1 = llama_get_logits_ith(ctx, 0)
    for v in range(vocab_size):
        l1[unsafe_offset=v] = p_l1[unsafe_offset=v]

    var s2_batch = llama_batch_init(1, 0, 1)
    s2_batch.token[unsafe_offset=0] = 4
    s2_batch.pos[unsafe_offset=0] = 2
    s2_batch.seq_id[unsafe_offset=0][unsafe_offset=0] = 2
    s2_batch.logits[unsafe_offset=0] = 1
    assert_equal(llama_decode(ctx, s2_batch), 0)
    var l2 = unsafe_alloc[Float32](vocab_size)
    var p_l2 = llama_get_logits_ith(ctx, 0)
    for v in range(vocab_size):
        l2[unsafe_offset=v] = p_l2[unsafe_offset=v]

    # 2. Independent fresh-context references: [1, 2, 3] and [1, 2, 4]
    var ref1 = llama_init_from_model(model, cparams)
    var r1_toks = unsafe_alloc[llama_token](3)
    r1_toks[unsafe_offset=0] = 1
    r1_toks[unsafe_offset=1] = 2
    r1_toks[unsafe_offset=2] = 3
    var r1_batch = llama_batch_get_one(r1_toks, 3)
    assert_equal(llama_decode(ref1, r1_batch), 0)
    var p_r1 = llama_get_logits_ith(ref1, 2)
    for v in range(vocab_size):
        assert_almost_equal(l1[unsafe_offset=v], p_r1[unsafe_offset=v], atol=1e-5)

    var ref2 = llama_init_from_model(model, cparams)
    var r2_toks = unsafe_alloc[llama_token](3)
    r2_toks[unsafe_offset=0] = 1
    r2_toks[unsafe_offset=1] = 2
    r2_toks[unsafe_offset=2] = 4
    var r2_batch = llama_batch_get_one(r2_toks, 3)
    assert_equal(llama_decode(ref2, r2_batch), 0)
    var p_r2 = llama_get_logits_ith(ref2, 2)
    for v in range(vocab_size):
        assert_almost_equal(l2[unsafe_offset=v], p_r2[unsafe_offset=v], atol=1e-5)

    # 3. Verify prefix_restore frees completion slots while keeping prompt [0, 2)
    llama_kv_cache_prefix_restore(ctx, 2)
    assert_equal(ctx[].kv_cache.cells[unsafe_offset=0].pos, 0)
    assert_equal(ctx[].kv_cache.cells[unsafe_offset=1].pos, 1)
    assert_equal(ctx[].kv_cache.cells[unsafe_offset=2].pos, -1)

    llama_batch_free(p_batch)
    llama_batch_free(s1_batch)
    llama_batch_free(s2_batch)
    llama_batch_free(r1_batch)
    llama_batch_free(r2_batch)
    p_toks.unsafe_free()
    r1_toks.unsafe_free()
    r2_toks.unsafe_free()
    l1.unsafe_free()
    l2.unsafe_free()
    llama_free(ctx)
    llama_free(ref1)
    llama_free(ref2)
    llama_model_free(model)
    embd.unsafe_free()
    norm.unsafe_free()
    wq.unsafe_free()
    wk.unsafe_free()
    wv.unsafe_free()
    wo.unsafe_free()
    wg.unsafe_free()
    wu.unsafe_free()
    wd.unsafe_free()
    print("  ✓ Prefix-shared multi-sequence KV cache parity verified")

def _random_buf(n: Int, seed: Int, scale: Float32) -> Pointer[Float32, MutUntrackedOrigin]:
    """ Allocate `n` deterministic pseudo-random floats in `[-scale, scale]`."""
    var p = unsafe_alloc[Float32](n)
    var s = seed
    for i in range(n):
        s = (s * 1103515245 + 12345) & 0x7FFFFFFF
        p[unsafe_offset=i] = (Float32((s >> 8) % 2001) / 1000.0 - 1.0) * scale
    return p

def _random_model(vocab_size: Int, sliding_window: Int = 0, partial: Bool = False) -> llama_model_p:
    """ Build a 2-layer random FP32 model whose output depends strongly on the attended history.

    `partial` leaves out the FFN norms, which forces the one-token-at-a-time fallback.
    """
    var dim = 32
    var ff = 64
    var kv_dim = 16
    var cfg = ModelConfig()
    cfg.arch = "llama"
    cfg.hidden_dim = dim
    cfg.intermediate_dim = ff
    cfg.n_heads = 4
    cfg.n_kv_heads = 2
    cfg.head_dim = 8
    cfg.n_layers = 2
    cfg.vocab_size = vocab_size
    cfg.max_seq_len = 128
    cfg.rope_theta = 100000.0
    cfg.rope_type = 2
    cfg.sliding_window = sliding_window
    var layers = List[LayerWeights]()
    for l in range(cfg.n_layers):
        var lw = LayerWeights()
        lw.attn_norm = _random_buf(dim, 10 + l, 1.0)
        if not partial:
            lw.ffn_norm = _random_buf(dim, 20 + l, 1.0)
        lw.wq = _random_buf(dim * dim, 30 + l, 0.4).unsafe_bitcast[UInt8]()
        lw.wk = _random_buf(kv_dim * dim, 40 + l, 0.4).unsafe_bitcast[UInt8]()
        lw.wv = _random_buf(kv_dim * dim, 50 + l, 0.4).unsafe_bitcast[UInt8]()
        lw.wo = _random_buf(dim * dim, 60 + l, 0.4).unsafe_bitcast[UInt8]()
        lw.w_gate = _random_buf(ff * dim, 70 + l, 0.3).unsafe_bitcast[UInt8]()
        lw.w_up = _random_buf(ff * dim, 80 + l, 0.3).unsafe_bitcast[UInt8]()
        lw.w_down = _random_buf(dim * ff, 90 + l, 0.3).unsafe_bitcast[UInt8]()
        layers.append(lw^)
    return llama_model_from_memory(
        cfg^, _random_buf(vocab_size * dim, 1, 0.5), _random_buf(dim, 2, 1.0), null_ptr[Float32](), layers^
    )

def _test_context(model: llama_model_p, n_ctx: Int, n_batch: Int = 16, n_threads: Int = 1) -> llama_context_p:
    """ Context with `n_ctx` KV slots (single-threaded by default)."""
    var cparams = llama_context_default_params()
    cparams.n_ctx = type_of(cparams.n_ctx)(n_ctx)
    cparams.n_batch = type_of(cparams.n_batch)(n_batch)
    cparams.n_threads = type_of(cparams.n_threads)(n_threads)
    return llama_init_from_model(model, cparams)

def _decode_one(ctx: llama_context_p, token: Int, pos: Int, seq: Int) -> Int32:
    """ Decode one token and return the `llama_decode` status."""
    var batch = llama_batch_init(1, 0, 1)
    batch.token[unsafe_offset=0] = Int32(token)
    batch.pos[unsafe_offset=0] = Int32(pos)
    batch.seq_id[unsafe_offset=0][unsafe_offset=0] = Int32(seq)
    batch.logits[unsafe_offset=0] = 1
    var rc = llama_decode(ctx, batch)
    llama_batch_free(batch)
    return rc

def _token(seq: Int, pos: Int, vocab_size: Int) -> Int:
    """ Deterministic token stream that differs between sequences."""
    return (seq * 13 + pos * 7 + 3) % vocab_size

def _check_interleaved(model: llama_model_p, vocab_size: Int, n_prompt: Int, share_prefix: Bool) raises:
    """ Interleave 4 sequences (0..3) and compare each step with a fresh single-sequence context."""
    var n_seq = 4
    var n_new = 12
    var ctx = _test_context(model, 128)
    for p in range(n_prompt):
        assert_equal(_decode_one(ctx, _token(99, p, vocab_size), p, 0), 0)
    if share_prefix:
        for s in range(1, n_seq):
            llama_kv_cache_seq_cp(ctx, 0, Int32(s), 0, Int32(n_prompt))

    var refs = List[llama_context_p]()
    for _ in range(n_seq):
        var ref_ctx = _test_context(model, 128)
        for p in range(n_prompt):
            assert_equal(_decode_one(ref_ctx, _token(99, p, vocab_size), p, 0), 0)
        refs.append(ref_ctx)

    for step in range(n_new):
        var pos = n_prompt + step
        # Highest sequence first, so that other sequences claim slots before seq 0 reaches them
        for s in range(n_seq - 1, -1, -1):
            var tok = _token(s, pos, vocab_size)
            assert_equal(_decode_one(ctx, tok, pos, s), 0)
            assert_equal(_decode_one(refs[s], tok, pos, 0), 0)
            var got = llama_get_logits_ith(ctx, 0)
            var want = llama_get_logits_ith(refs[s], 0)
            for v in range(vocab_size):
                assert_almost_equal(got[unsafe_offset=v], want[unsafe_offset=v], atol=1e-5)

    for s in range(n_seq):
        llama_free(refs[s])
    llama_free(ctx)

def test_interleaved_sequences_including_seq0() raises:
    print("Testing interleaved rollouts that keep using seq 0...")
    var vocab_size = 48
    var model = _random_model(vocab_size)
    _check_interleaved(model, vocab_size, n_prompt=4, share_prefix=True)
    # Independent sequences, never forked with seq_cp
    _check_interleaved(model, vocab_size, n_prompt=0, share_prefix=False)
    llama_model_free(model)
    print("  ✓ Interleaved sequences 0..3 match independent decodes")

def test_full_kv_cache_is_reported() raises:
    print("Testing llama_decode status when the KV cache is full...")
    var vocab_size = 48
    var model = _random_model(vocab_size)

    # 1. Forked sequences: 4 prompt + 2 + 2 completion tokens fill 8 slots
    var ctx = _test_context(model, 8)
    for p in range(4):
        assert_equal(_decode_one(ctx, _token(99, p, vocab_size), p, 0), 0)
    llama_kv_cache_seq_cp(ctx, 0, 1, 0, 4)
    llama_kv_cache_seq_cp(ctx, 0, 2, 0, 4)
    assert_equal(_decode_one(ctx, 5, 4, 1), 0)
    assert_equal(_decode_one(ctx, 6, 4, 2), 0)

    # 2. A 3-token batch does not fit in the 2 remaining slots: rejected as a whole
    var big = llama_batch_init(3, 0, 1)
    for i in range(3):
        big.token[unsafe_offset=i] = 7
        big.pos[unsafe_offset=i] = Int32(5 + i)
        big.seq_id[unsafe_offset=i][unsafe_offset=0] = 1
    assert_equal(llama_decode(ctx, big), 1)
    llama_batch_free(big)
    var n_free = 0
    for i in range(8):
        if ctx[].kv_cache.cells[unsafe_offset=i].pos == -1:
            n_free += 1
    assert_equal(n_free, 2)

    # 3. The last slots are still usable, and then the cache reports that it is full
    assert_equal(_decode_one(ctx, 7, 5, 1), 0)
    assert_equal(_decode_one(ctx, 8, 5, 2), 0)
    assert_equal(_decode_one(ctx, 9, 6, 1), 1)
    for p in range(4):
        assert_equal(ctx[].kv_cache.cells[unsafe_offset=p].pos, Int32(p))
        assert_true(ctx[].kv_cache.has_seq(p, 1))

    # 4. Releasing a sequence makes room again
    assert_true(llama_kv_cache_seq_rm(ctx, 2, -1, -1))
    assert_equal(_decode_one(ctx, 9, 6, 1), 0)
    llama_free(ctx)

    # 5. Single sequence: a position outside the context is rejected, one token or batched
    var flat = _test_context(model, 8)
    var toks = unsafe_alloc[llama_token](9)
    for i in range(9):
        toks[unsafe_offset=i] = Int32(i)
    var too_long = llama_batch_get_one(toks, 9)
    assert_equal(llama_decode(flat, too_long), 1)
    var fits = llama_batch_get_one(toks, 8)
    assert_equal(llama_decode(flat, fits), 0)
    assert_equal(_decode_one(flat, 1, 8, 0), 1)
    llama_batch_free(too_long)
    llama_batch_free(fits)
    toks.unsafe_free()
    llama_free(flat)
    llama_model_free(model)
    print("  ✓ Full KV cache returns 1 and leaves the cache intact")

def test_state_roundtrip_multi_seq() raises:
    print("Testing state save/restore of a forked multi-sequence context...")
    var vocab_size = 48
    var n_ctx = 24
    var model = _random_model(vocab_size)

    # 4 prompt tokens on seq 0, shared with seqs 1 and 2, then 4 tokens each: 16 of 24 slots
    var ctx = _test_context(model, n_ctx)
    for p in range(4):
        assert_equal(_decode_one(ctx, _token(99, p, vocab_size), p, 0), 0)
    for s in range(1, 3):
        llama_kv_cache_seq_cp(ctx, 0, Int32(s), 0, 4)
    for pos in range(4, 8):
        for s in range(2, -1, -1):
            assert_equal(_decode_one(ctx, _token(s, pos, vocab_size), pos, s), 0)

    var size = llama_state_get_size(ctx)
    var state = unsafe_alloc[UInt8](Int(size))
    assert_equal(llama_state_get_data(ctx, state, size), size)

    # Restore into a fresh context: metadata of every cell and the cache mode must survive
    var restored = _test_context(model, n_ctx)
    assert_equal(llama_state_set_data(restored, state, size), size)
    assert_true(restored[].kv_cache.multi_seq_active)
    for i in range(n_ctx):
        ref want = ctx[].kv_cache.cells[unsafe_offset=i]
        ref got = restored[].kv_cache.cells[unsafe_offset=i]
        assert_equal(got.pos, want.pos)
        assert_equal(got.seq_id, want.seq_id)
        assert_equal(got.seq_mask, want.seq_mask)

    # Both contexts must continue identically. Seq 0 goes first: without the mode flag it would
    # fall back to position-indexed slots and overwrite the other sequences.
    for pos in range(8, 10):
        for s in range(3):
            var tok = _token(s, pos, vocab_size)
            assert_equal(_decode_one(ctx, tok, pos, s), 0)
            assert_equal(_decode_one(restored, tok, pos, s), 0)
            for v in range(vocab_size):
                assert_equal(
                    llama_get_logits_ith(restored, 0)[unsafe_offset=v],
                    llama_get_logits_ith(ctx, 0)[unsafe_offset=v],
                )

    # A single-sequence state resets the mode of a context that was forked before
    var flat = _test_context(model, n_ctx)
    assert_equal(_decode_one(flat, 1, 0, 0), 0)
    assert_equal(llama_state_get_data(flat, state, size), size)
    assert_equal(llama_state_set_data(restored, state, size), size)
    assert_true(not restored[].kv_cache.multi_seq_active)

    # Rejected without touching the context: truncated data, other shape, old format version
    var header = state.unsafe_bitcast[UInt64]()
    var zero = UInt64(0)
    assert_equal(llama_state_set_data(ctx, state, size - 1), zero)
    header[unsafe_offset=3] = size - 64
    assert_equal(llama_state_set_data(ctx, state, size), zero)
    header[unsafe_offset=3] = size
    header[unsafe_offset=0] = 0x4C4C414D4F4A4F53
    assert_equal(llama_state_set_data(ctx, state, size), zero)
    assert_true(ctx[].kv_cache.multi_seq_active)

    state.unsafe_free()
    llama_free(flat)
    llama_free(restored)
    llama_free(ctx)
    llama_model_free(model)
    print("  ✓ Multi-sequence state round-trip verified")

def _check_batch(
        ctx: llama_context_p, ref_ctx: llama_context_p, toks: List[Int], poss: List[Int], seqs: List[Int], vocab_size: Int
    ) raises:
    """ Decode the entries as one batch in `ctx` and one at a time in `ref_ctx`; logits must be identical.

    Every third entry asks for no logits, and its row must stay untouched.
    """
    var n = len(toks)
    var batch = llama_batch_init(Int32(n), 0, 1)
    for i in range(n):
        batch.token[unsafe_offset=i] = Int32(toks[i])
        batch.pos[unsafe_offset=i] = Int32(poss[i])
        batch.seq_id[unsafe_offset=i][unsafe_offset=0] = Int32(seqs[i])
        batch.logits[unsafe_offset=i] = 0 if i % 3 == 2 else 1
        llama_get_logits_ith(ctx, Int32(i))[unsafe_offset=0] = -777.0
    assert_equal(llama_decode(ctx, batch), 0)
    llama_batch_free(batch)
    for i in range(n):
        assert_equal(_decode_one(ref_ctx, toks[i], poss[i], seqs[i]), 0)
        var got = llama_get_logits_ith(ctx, Int32(i))
        if i % 3 == 2:
            assert_equal(got[unsafe_offset=0], Float32(-777.0))
            continue
        var want = llama_get_logits_ith(ref_ctx, 0)
        for v in range(vocab_size):
            assert_equal(got[unsafe_offset=v], want[unsafe_offset=v])
    for i in range(ctx[].max_ctx):  # same slots, same owners
        assert_equal(ctx[].kv_cache.cells[unsafe_offset=i].pos, ref_ctx[].kv_cache.cells[unsafe_offset=i].pos)
        assert_equal(ctx[].kv_cache.cells[unsafe_offset=i].seq_mask, ref_ctx[].kv_cache.cells[unsafe_offset=i].seq_mask)

def _check_batched_rollouts(vocab_size: Int, n_threads: Int, sliding_window: Int, partial: Bool) raises:
    """ Batched decoding of 5 forked sequences vs one token at a time."""
    var model = _random_model(vocab_size, sliding_window, partial)
    var n_seq = 5
    var n_prompt = 6
    var ctx = _test_context(model, 160, 64, n_threads)
    var ref_ctx = _test_context(model, 160, 64, n_threads)
    var fresh = _test_context(model, 160, 64, n_threads)  # never forked: follows sequence 3 alone
    for p in range(n_prompt):
        assert_equal(_decode_one(ctx, _token(99, p, vocab_size), p, 0), 0)
        assert_equal(_decode_one(ref_ctx, _token(99, p, vocab_size), p, 0), 0)
        assert_equal(_decode_one(fresh, _token(99, p, vocab_size), p, 0), 0)
    for s in range(1, n_seq):
        llama_kv_cache_seq_cp(ctx, 0, Int32(s), 0, Int32(n_prompt))
        llama_kv_cache_seq_cp(ref_ctx, 0, Int32(s), 0, Int32(n_prompt))

    # 1. Rollout steps: the next token of every sequence in one batch
    for step in range(6):
        var pos = n_prompt + step
        var toks = List[Int]()
        var poss = List[Int]()
        var seqs = List[Int]()
        for s in range(n_seq - 1, -1, -1):  # sequence 3 is entry 1, which has logits
            toks.append(_token(s, pos, vocab_size))
            poss.append(pos)
            seqs.append(s)
        _check_batch(ctx, ref_ctx, toks, poss, seqs, vocab_size)
        # ... and a rollout must equal an independent decode of the same text
        assert_equal(_decode_one(fresh, _token(3, pos, vocab_size), pos, 0), 0)
        for v in range(vocab_size):
            assert_equal(llama_get_logits_ith(ctx, 1)[unsafe_offset=v], llama_get_logits_ith(fresh, 0)[unsafe_offset=v])

    # 2. One sequence finishes and its slots are reused by the others, which have different lengths.
    #    40 entries span two internal batches of 32.
    assert_true(llama_kv_cache_seq_rm(ctx, 2, -1, -1))
    assert_true(llama_kv_cache_seq_rm(ref_ctx, 2, -1, -1))
    var toks = List[Int]()
    var poss = List[Int]()
    var seqs = List[Int]()
    for i in range(16):
        for s in range(5):
            if s == 2 or i >= 4 * (s + 1) - (4 if s > 2 else 0):
                continue
            toks.append(_token(s, 12 + i, vocab_size))
            poss.append(12 + i)
            seqs.append(s)
    assert_equal(len(toks), 40)
    _check_batch(ctx, ref_ctx, toks, poss, seqs, vocab_size)

    # 3. A position decoded twice in one batch: the first version must not see the second
    var toks2: List[Int] = [5, 9, 11, 13, 17, 19]
    var poss2: List[Int] = [16, 17, 20, 16, 17, 18]
    var seqs2: List[Int] = [0, 0, 1, 0, 0, 0]
    _check_batch(ctx, ref_ctx, toks2, poss2, seqs2, vocab_size)

    llama_free(ctx)
    llama_free(ref_ctx)
    llama_free(fresh)
    llama_model_free(model)

def test_batched_multi_seq_decode() raises:
    print("Testing batched decoding of several sequences...")
    _check_batched_rollouts(48, n_threads=1, sliding_window=0, partial=False)
    _check_batched_rollouts(48, n_threads=2, sliding_window=0, partial=False)
    _check_batched_rollouts(48, n_threads=1, sliding_window=7, partial=False)
    _check_batched_rollouts(48, n_threads=1, sliding_window=0, partial=True)
    print("  ✓ Batched logits are identical to one-at-a-time decoding")

def test_layer_ranges_llama() raises:
    """ A Llama-type model run as layer 0, then layer 1, gives the bits of a full run. Slots left incomplete can be
    decoded again one token at a time (the path that does not use batches). MoE and partial models are refused."""
    print("Testing layer ranges on a Llama-type model...")
    var vocab = 48
    var n = 10
    var model = _random_model(vocab)
    var ctx = _test_context(model, 32)
    var batch = llama_batch_init(Int32(n), 0, 1)
    for i in range(n):
        batch.token[unsafe_offset=i] = Int32(_token(1, i, vocab))
        batch.pos[unsafe_offset=i] = Int32(i)
        batch.logits[unsafe_offset=i] = 1
    assert_equal(llama_decode(ctx, batch), 0)
    var want = unsafe_alloc[Float32](n * vocab)
    for i in range(n * vocab):
        want[unsafe_offset=i] = llama_get_logits_ith(ctx, 0)[unsafe_offset=i]
    llama_kv_cache_clear(ctx)
    var hidden = unsafe_alloc[Float32](n * 32)
    assert_equal(llama_decode_layers(ctx, batch, 0, 1, hidden), 0)
    assert_equal(_decode_one(ctx, 3, n, 0), -1)  # the earlier tokens lack layer 1
    assert_equal(llama_decode_layers(ctx, batch, 1, 2, hidden), 0)
    for i in range(n * vocab):
        assert_equal(llama_get_logits_ith(ctx, 0)[unsafe_offset=i], want[unsafe_offset=i])
    assert_equal(llama_decode_layers(ctx, batch, 0, 1, hidden), 0)
    for i in range(n):
        assert_equal(_decode_one(ctx, _token(1, i, vocab), i, 0), 0)
        for v in range(vocab):
            assert_almost_equal(llama_get_logits_ith(ctx, 0)[unsafe_offset=v], want[unsafe_offset=i * vocab + v], atol=1e-4)
    llama_free(ctx)
    llama_model_free(model)
    var partial = _random_model(vocab, partial=True)
    var ctx2 = _test_context(partial, 32)
    assert_equal(llama_decode_layers(ctx2, batch, 0, 1, hidden), -1)
    llama_free(ctx2)
    llama_model_free(partial)
    llama_batch_free(batch)
    hidden.unsafe_free()
    want.unsafe_free()
    print("  ✓ Layer ranges on a Llama-type model")

def main() raises:
    print("============================================================")
    print("Running Phase 3 Test Suite")
    print("============================================================")
    test_pagetable_allocation()
    test_kv_cache_seq_ops()
    test_batch_lifecycle()
    test_full_decode_pipeline()
    test_prefix_shared_multi_seq_kv_cache()
    test_interleaved_sequences_including_seq0()
    test_full_kv_cache_is_reported()
    test_state_roundtrip_multi_seq()
    test_batched_multi_seq_decode()
    test_layer_ranges_llama()
    print("All Phase 3 tests passed! ✓")


""" Unit tests for Phase 3: KV Cache, PageTable, llama_batch, context, and multi-layer llama_decode."""

from std.testing import assert_true, assert_equal, assert_almost_equal
from std.memory.alloc import unsafe_alloc

from llamojo import (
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

def main() raises:
    print("============================================================")
    print("Running Phase 3 Test Suite")
    print("============================================================")
    test_pagetable_allocation()
    test_kv_cache_seq_ops()
    test_batch_lifecycle()
    test_full_decode_pipeline()
    test_prefix_shared_multi_seq_kv_cache()
    print("All Phase 3 tests passed! ✓")


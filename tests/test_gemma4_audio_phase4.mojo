""" Unit & mixed-prefill tests for Gemma 4 Audio Phase 4 (`batch.embd` + `pad_token_id=0` PLE).

Tests:
1. `test_gemma4_embd_vs_token0_and_ple_pad`:
   - Verifies bit-exact parity (`atol=1e-5`) between `forward_gemma4_single_token(token=0)`
     and `forward_gemma4_single_embd(token_embd[0] * sqrt(dim))`.
   - Verifies that `forward_gemma4_single_embd` uses `pad_token_id = 0` for `per_layer_token_embd`
     rather than another token's PLE row, and does NOT apply an extra `sqrt(dim)` scale.
2. `test_gemma4_mixed_prefill_llama_decode`:
   - Loads a minimal synthetic `gemma4` GGUF via `llama_model_load_from_file` and runs
     mixed sequential `llama_decode` prefill (`text[2] -> batch.embd[3] -> text[1]`),
     verifying `ctx[].n_tokens == 6` and finite softcapped logits within `[-30.0, 30.0]`.
"""

from std.collections import List
from std.ffi import external_call
from std.math import sqrt, isnan, isinf
from std.memory import Pointer, bitcast, unsafe_memset_zero
from std.memory.alloc import unsafe_alloc
from std.testing import assert_true, assert_equal, assert_almost_equal

from llamojo import (
    GGUF_MAGIC,
    GGUF_VERSION,
    GGUF_DEFAULT_ALIGNMENT,
    GGUFValueType,
    GGMLType,
    ggml_type_size_in_bytes,
    ModelConfig,
    LayerWeights,
    forward_gemma4_single_token,
    forward_gemma4_single_embd,
    llama_backend_init,
    llama_model_default_params,
    llama_context_default_params,
    llama_model_load_from_file,
    llama_model_free,
    llama_init_from_model,
    llama_free,
    llama_batch_init,
    llama_batch_free,
    llama_decode,
    llama_get_logits_ith,
)
from llamojo.gguf import align_offset

comptime FloatPtr = Pointer[Float32, MutUntrackedOrigin]
comptime BytePtr = Pointer[UInt8, MutUntrackedOrigin]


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


def _fill_pattern(ptr: FloatPtr, n: Int, seed: Int, scale: Float32):
    for i in range(n):
        var v = ((seed * 29 + i * 13 + 5) % 19) - 9
        ptr[unsafe_offset=i] = Float32(v) * scale


def test_gemma4_embd_vs_token0_and_ple_pad() raises:
    print("Testing forward_gemma4_single_embd parity with token=0 and pad_token_id=0 PLE...")
    var dim = 256
    var ple_dim = 32
    var ffn = 6144
    var n_layers = 1
    var vocab = 8
    var max_ctx = 8

    var cfg = ModelConfig()
    cfg.arch = "gemma4"
    cfg.hidden_dim = dim
    cfg.intermediate_dim = ffn
    cfg.n_heads = 1
    cfg.n_kv_heads = 1
    cfg.head_dim = 512
    cfg.head_dim_swa = 256
    cfg.n_layers = n_layers
    cfg.ple_dim = ple_dim
    cfg.norm_eps = 1e-6
    cfg.logit_softcap = 30.0
    cfg.vocab_size = vocab

    # Allocate token_embd [vocab, dim] and PLE tensors
    var tok_embd = unsafe_alloc[Float32](vocab * dim)
    _fill_pattern(tok_embd, vocab * dim, 1, 0.02)
    # Make token 3 share exact token_embd row with token 0
    for d in range(dim):
        tok_embd[unsafe_offset=3 * dim + d] = tok_embd[unsafe_offset=d]

    var ple_tok_embd = unsafe_alloc[Float32](vocab * ple_dim)
    _fill_pattern(ple_tok_embd, vocab * ple_dim, 2, 0.03)
    # Ensure row 3 in per_layer_token_embd differs strongly from row 0
    for d in range(ple_dim):
        ple_tok_embd[unsafe_offset=3 * ple_dim + d] = ple_tok_embd[unsafe_offset=d] + Float32(0.75)

    var ple_model_proj = unsafe_alloc[Float32](ple_dim * dim)
    _fill_pattern(ple_model_proj, ple_dim * dim, 3, 0.01)
    var ple_proj_norm = unsafe_alloc[Float32](ple_dim)
    for i in range(ple_dim):
        ple_proj_norm[unsafe_offset=i] = 1.0

    # Layer 0 weights (SWA head_dim=256, FFN=6144)
    var attn_norm = unsafe_alloc[Float32](dim)
    var ffn_norm = unsafe_alloc[Float32](dim)
    var q_norm = unsafe_alloc[Float32](256)
    var k_norm = unsafe_alloc[Float32](256)
    var post_attn_norm = unsafe_alloc[Float32](dim)
    var post_ffw_norm = unsafe_alloc[Float32](dim)
    var post_norm = unsafe_alloc[Float32](dim)
    for i in range(dim):
        attn_norm[unsafe_offset=i] = 1.0
        ffn_norm[unsafe_offset=i] = 1.0
        q_norm[unsafe_offset=i] = 1.0
        k_norm[unsafe_offset=i] = 1.0
        post_attn_norm[unsafe_offset=i] = 1.0
        post_ffw_norm[unsafe_offset=i] = 1.0
        post_norm[unsafe_offset=i] = 1.0

    var wq = unsafe_alloc[Float32](256 * dim)
    var wk = unsafe_alloc[Float32](256 * dim)
    var wv = unsafe_alloc[Float32](256 * dim)
    var wo = unsafe_alloc[Float32](dim * 256)
    var w_gate = unsafe_alloc[Float32](ffn * dim)
    var w_up = unsafe_alloc[Float32](ffn * dim)
    var w_down = unsafe_alloc[Float32](dim * ffn)
    var inp_gate = unsafe_alloc[Float32](ple_dim * dim)
    var proj = unsafe_alloc[Float32](dim * ple_dim)

    _fill_pattern(wq, 256 * dim, 4, 0.005)
    _fill_pattern(wk, 256 * dim, 5, 0.005)
    _fill_pattern(wv, 256 * dim, 6, 0.005)
    _fill_pattern(wo, dim * 256, 7, 0.005)
    _fill_pattern(w_gate, ffn * dim, 8, 0.002)
    _fill_pattern(w_up, ffn * dim, 9, 0.002)
    _fill_pattern(w_down, dim * ffn, 10, 0.002)
    _fill_pattern(inp_gate, ple_dim * dim, 11, 0.02)
    _fill_pattern(proj, dim * ple_dim, 12, 0.02)

    var layers = unsafe_alloc[LayerWeights](1)
    layers[0] = LayerWeights()
    layers[0].attn_norm = attn_norm
    layers[0].ffn_norm = ffn_norm
    layers[0].wq = wq.unsafe_bitcast[UInt8]()
    layers[0].wk = wk.unsafe_bitcast[UInt8]()
    layers[0].wv = wv.unsafe_bitcast[UInt8]()
    layers[0].wo = wo.unsafe_bitcast[UInt8]()
    layers[0].w_gate = w_gate.unsafe_bitcast[UInt8]()
    layers[0].w_up = w_up.unsafe_bitcast[UInt8]()
    layers[0].w_down = w_down.unsafe_bitcast[UInt8]()
    layers[0].attn_q_norm = q_norm
    layers[0].attn_k_norm = k_norm
    layers[0].post_attention_norm = post_attn_norm
    layers[0].post_ffw_norm = post_ffw_norm
    layers[0].inp_gate = inp_gate.unsafe_bitcast[UInt8]()
    layers[0].proj = proj.unsafe_bitcast[UInt8]()
    layers[0].post_norm = post_norm
    # Per-layer plan (normally filled from the GGUF by gemma4_apply_layer_plan)
    layers[0].g4_is_swa = True
    layers[0].g4_n_heads = 1
    layers[0].g4_n_kv_heads = 1
    layers[0].g4_head_dim = 256
    layers[0].g4_ffn_dim = ffn
    layers[0].g4_rope_theta = 10000.0
    layers[0].g4_n_rot = 256
    layers[0].g4_kv_layer = 0

    var k_cache = unsafe_alloc[Float32](max_ctx * 512)
    var v_cache = unsafe_alloc[Float32](max_ctx * 512)
    var x = unsafe_alloc[Float32](dim)
    var xb = unsafe_alloc[Float32](dim)
    var xb2 = unsafe_alloc[Float32](dim)
    var hb = unsafe_alloc[Float32](ffn)
    var hb2 = unsafe_alloc[Float32](ffn)
    var q = unsafe_alloc[Float32](dim)
    var k_buf = unsafe_alloc[Float32](512)
    var v_buf = unsafe_alloc[Float32](512)
    var att_buf = unsafe_alloc[Float32](max_ctx)
    var ple_buf = unsafe_alloc[Float32](ple_dim)
    var ple_tok_buf = unsafe_alloc[Float32](ple_dim)
    var ple_proj_buf = unsafe_alloc[Float32](ple_dim)
    var gate_buf = unsafe_alloc[Float32](ple_dim)
    var proj_buf = unsafe_alloc[Float32](dim)

    var out_tok0 = unsafe_alloc[Float32](dim)
    var out_embd0 = unsafe_alloc[Float32](dim)
    var out_tok3 = unsafe_alloc[Float32](dim)
    var out_unscaled = unsafe_alloc[Float32](dim)

    # 1. token=0 via token ID path
    unsafe_memset_zero(k_cache, max_ctx * 512)
    unsafe_memset_zero(v_cache, max_ctx * 512)
    forward_gemma4_single_token(
        Int32(0), 0, cfg,
        tok_embd.unsafe_bitcast[UInt8](), GGMLType.F32,
        ple_tok_embd.unsafe_bitcast[UInt8](), GGMLType.F32,
        ple_model_proj.unsafe_bitcast[UInt8](), GGMLType.F32,
        ple_proj_norm, layers, k_cache, v_cache, max_ctx,
        x, xb, xb2, hb, hb2, q, k_buf, v_buf, att_buf,
        ple_buf, ple_tok_buf, ple_proj_buf, gate_buf, proj_buf,
    )
    for i in range(dim):
        out_tok0[unsafe_offset=i] = x[unsafe_offset=i]

    # 2. Pre-scaled token_embd[0] * sqrt(dim) via batch.embd path -> must match token=0
    var embd_scaled = unsafe_alloc[Float32](dim)
    var s = sqrt(Float32(dim))
    for i in range(dim):
        embd_scaled[unsafe_offset=i] = tok_embd[unsafe_offset=i] * s

    unsafe_memset_zero(k_cache, max_ctx * 512)
    unsafe_memset_zero(v_cache, max_ctx * 512)
    forward_gemma4_single_embd(
        embd_scaled, 0, cfg,
        tok_embd.unsafe_bitcast[UInt8](), GGMLType.F32,
        ple_tok_embd.unsafe_bitcast[UInt8](), GGMLType.F32,
        ple_model_proj.unsafe_bitcast[UInt8](), GGMLType.F32,
        ple_proj_norm, layers, k_cache, v_cache, max_ctx,
        x, xb, xb2, hb, hb2, q, k_buf, v_buf, att_buf,
        ple_buf, ple_tok_buf, ple_proj_buf, gate_buf, proj_buf,
    )
    for i in range(dim):
        out_embd0[unsafe_offset=i] = x[unsafe_offset=i]
        assert_almost_equal(out_tok0[unsafe_offset=i], out_embd0[unsafe_offset=i], atol=1e-5)

    # 3. token=3 (same token_embd, different PLE row) -> must differ from out_embd0
    unsafe_memset_zero(k_cache, max_ctx * 512)
    unsafe_memset_zero(v_cache, max_ctx * 512)
    forward_gemma4_single_token(
        Int32(3), 0, cfg,
        tok_embd.unsafe_bitcast[UInt8](), GGMLType.F32,
        ple_tok_embd.unsafe_bitcast[UInt8](), GGMLType.F32,
        ple_model_proj.unsafe_bitcast[UInt8](), GGMLType.F32,
        ple_proj_norm, layers, k_cache, v_cache, max_ctx,
        x, xb, xb2, hb, hb2, q, k_buf, v_buf, att_buf,
        ple_buf, ple_tok_buf, ple_proj_buf, gate_buf, proj_buf,
    )
    var diff_ple: Float32 = 0.0
    for i in range(dim):
        var d = out_embd0[unsafe_offset=i] - x[unsafe_offset=i]
        diff_ple += d if d >= 0.0 else -d
    assert_true(diff_ple > 1e-2)

    # 4. Unscaled token_embd[0] via forward_gemma4_single_embd -> must differ (no sqrt(dim) applied)
    unsafe_memset_zero(k_cache, max_ctx * 512)
    unsafe_memset_zero(v_cache, max_ctx * 512)
    forward_gemma4_single_embd(
        tok_embd, 0, cfg,
        tok_embd.unsafe_bitcast[UInt8](), GGMLType.F32,
        ple_tok_embd.unsafe_bitcast[UInt8](), GGMLType.F32,
        ple_model_proj.unsafe_bitcast[UInt8](), GGMLType.F32,
        ple_proj_norm, layers, k_cache, v_cache, max_ctx,
        x, xb, xb2, hb, hb2, q, k_buf, v_buf, att_buf,
        ple_buf, ple_tok_buf, ple_proj_buf, gate_buf, proj_buf,
    )
    var diff_scale: Float32 = 0.0
    for i in range(dim):
        var d = out_embd0[unsafe_offset=i] - x[unsafe_offset=i]
        diff_scale += d if d >= 0.0 else -d
    assert_true(diff_scale > 1.0)

    embd_scaled.unsafe_free()
    out_tok0.unsafe_free()
    out_embd0.unsafe_free()
    out_tok3.unsafe_free()
    out_unscaled.unsafe_free()
    tok_embd.unsafe_free()
    ple_tok_embd.unsafe_free()
    ple_model_proj.unsafe_free()
    ple_proj_norm.unsafe_free()
    attn_norm.unsafe_free()
    ffn_norm.unsafe_free()
    q_norm.unsafe_free()
    k_norm.unsafe_free()
    post_attn_norm.unsafe_free()
    post_ffw_norm.unsafe_free()
    post_norm.unsafe_free()
    wq.unsafe_free()
    wk.unsafe_free()
    wv.unsafe_free()
    wo.unsafe_free()
    w_gate.unsafe_free()
    w_up.unsafe_free()
    w_down.unsafe_free()
    inp_gate.unsafe_free()
    proj.unsafe_free()
    layers.unsafe_free()
    k_cache.unsafe_free()
    v_cache.unsafe_free()
    x.unsafe_free()
    xb.unsafe_free()
    xb2.unsafe_free()
    hb.unsafe_free()
    hb2.unsafe_free()
    q.unsafe_free()
    k_buf.unsafe_free()
    v_buf.unsafe_free()
    att_buf.unsafe_free()
    ple_buf.unsafe_free()
    ple_tok_buf.unsafe_free()
    ple_proj_buf.unsafe_free()
    gate_buf.unsafe_free()
    proj_buf.unsafe_free()
    print("  ✓ forward_gemma4_single_embd parity, pad_token_id=0 PLE, and unscaled input verified")


struct _SynG4Tensor(Copyable, Movable):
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


def _write_synthetic_gemma4_gguf(path: String) raises:
    var dim = 256
    var ffn = 6144
    var n_heads = 1
    var n_kv_heads = 1
    var n_layers = 1
    var ple_dim = 32
    var vocab = 16

    var tensors = List[_SynG4Tensor]()
    tensors.append(_SynG4Tensor("token_embd.weight", _d2(dim, vocab), 1, 0.02))
    tensors.append(_SynG4Tensor("output_norm.weight", _d1(dim), 2, 0.0, True, 1.0))
    tensors.append(_SynG4Tensor("per_layer_token_embd.weight", _d2(n_layers * ple_dim, vocab), 3, 0.02))
    tensors.append(_SynG4Tensor("per_layer_model_proj.weight", _d2(dim, n_layers * ple_dim), 4, 0.01))
    tensors.append(_SynG4Tensor("per_layer_proj_norm.weight", _d1(ple_dim), 5, 0.0, True, 1.0))

    tensors.append(_SynG4Tensor("blk.0.attn_norm.weight", _d1(dim), 6, 0.0, True, 1.0))
    tensors.append(_SynG4Tensor("blk.0.ffn_norm.weight", _d1(dim), 7, 0.0, True, 1.0))
    tensors.append(_SynG4Tensor("blk.0.attn_q.weight", _d2(dim, 256), 8, 0.005))
    tensors.append(_SynG4Tensor("blk.0.attn_k.weight", _d2(dim, 256), 9, 0.005))
    tensors.append(_SynG4Tensor("blk.0.attn_v.weight", _d2(dim, 256), 10, 0.005))
    tensors.append(_SynG4Tensor("blk.0.attn_output.weight", _d2(256, dim), 11, 0.005))
    tensors.append(_SynG4Tensor("blk.0.ffn_gate.weight", _d2(dim, ffn), 12, 0.002))
    tensors.append(_SynG4Tensor("blk.0.ffn_up.weight", _d2(dim, ffn), 13, 0.002))
    tensors.append(_SynG4Tensor("blk.0.ffn_down.weight", _d2(ffn, dim), 14, 0.002))
    tensors.append(_SynG4Tensor("blk.0.attn_q_norm.weight", _d1(256), 15, 0.0, True, 1.0))
    tensors.append(_SynG4Tensor("blk.0.attn_k_norm.weight", _d1(256), 16, 0.0, True, 1.0))
    tensors.append(_SynG4Tensor("blk.0.post_attention_norm.weight", _d1(dim), 17, 0.0, True, 1.0))
    tensors.append(_SynG4Tensor("blk.0.post_ffw_norm.weight", _d1(dim), 18, 0.0, True, 1.0))
    tensors.append(_SynG4Tensor("blk.0.inp_gate.weight", _d2(dim, ple_dim), 19, 0.02))
    tensors.append(_SynG4Tensor("blk.0.proj.weight", _d2(ple_dim, dim), 20, 0.02))
    tensors.append(_SynG4Tensor("blk.0.post_norm.weight", _d1(dim), 21, 0.0, True, 1.0))

    var cur_off: UInt64 = 0
    for i in range(len(tensors)):
        tensors[i].offset = cur_off
        cur_off = align_offset(cur_off + tensors[i].n_bytes, GGUF_DEFAULT_ALIGNMENT)

    var buf = List[UInt8]()
    _w_u32(buf, GGUF_MAGIC)
    _w_u32(buf, GGUF_VERSION)
    _w_u64(buf, UInt64(len(tensors)))
    _w_u64(buf, UInt64(15))

    _w_str(buf, "general.architecture")
    _w_u32(buf, GGUFValueType.STRING)
    _w_str(buf, "gemma4")

    _w_str(buf, "general.name")
    _w_u32(buf, GGUFValueType.STRING)
    _w_str(buf, "synthetic-gemma4-phase4")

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
    _w_u32(buf, UInt32(64))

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

    _w_str(buf, "tokenizer.ggml.tokens")
    _w_u32(buf, GGUFValueType.ARRAY)
    _w_u32(buf, GGUFValueType.STRING)
    _w_u64(buf, UInt64(vocab))
    for i in range(vocab):
        _w_str(buf, "tok_" + String(i))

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


def test_gemma4_mixed_prefill_llama_decode() raises:
    print("Testing mixed text + batch.embd prefill through llama_decode...")
    var path = String("models/llamojo_p4_gemma4.gguf")
    _write_synthetic_gemma4_gguf(path)

    llama_backend_init()
    var mparams = llama_model_default_params()
    var model = llama_model_load_from_file(path, mparams)
    var cparams = llama_context_default_params()
    cparams.n_ctx = 32
    cparams.n_batch = 16
    cparams.n_threads = 2
    var ctx = llama_init_from_model(model, cparams)

    # 1. Text prefix: 2 tokens at pos 0, 1
    var b_text1 = llama_batch_init(2, embd=0, n_seq_max=1)
    b_text1.token[unsafe_offset=0] = 2
    b_text1.token[unsafe_offset=1] = 5
    b_text1.pos[unsafe_offset=0] = 0
    b_text1.pos[unsafe_offset=1] = 1
    b_text1.logits[unsafe_offset=0] = 0
    b_text1.logits[unsafe_offset=1] = 0
    assert_equal(llama_decode(ctx, b_text1), Int32(0))
    llama_batch_free(b_text1)

    # 2. Soft audio embeddings: 3 embeddings at pos 2, 3, 4
    var b_embd = llama_batch_init(3, embd=256, n_seq_max=1)
    for t in range(3):
        b_embd.pos[unsafe_offset=t] = Int32(2 + t)
        b_embd.logits[unsafe_offset=t] = 0
        for d in range(256):
            b_embd.embd[unsafe_offset=t * 256 + d] = Float32(((t * 7 + d) % 11) - 5) * 0.05
    assert_equal(llama_decode(ctx, b_embd), Int32(0))
    llama_batch_free(b_embd)

    # 3. Text suffix: 1 token at pos 5 with logits requested
    var b_text2 = llama_batch_init(1, embd=0, n_seq_max=1)
    b_text2.token[unsafe_offset=0] = 7
    b_text2.pos[unsafe_offset=0] = 5
    b_text2.logits[unsafe_offset=0] = 1
    assert_equal(llama_decode(ctx, b_text2), Int32(0))
    llama_batch_free(b_text2)

    assert_equal(ctx[].n_tokens, 6)
    var logits = llama_get_logits_ith(ctx, 0)
    var abs_sum: Float32 = 0.0
    for v in range(16):
        var lv = logits[unsafe_offset=v]
        assert_true(not isnan(lv) and not isinf(lv))
        assert_true(lv >= -30.001 and lv <= 30.001)
        abs_sum += lv if lv >= 0.0 else -lv
    assert_true(abs_sum > 0.01)

    llama_free(ctx)
    llama_model_free(model)
    _unlink_file(path)
    print("  ✓ Mixed text + batch.embd llama_decode prefill (6 tokens, softcapped logits) verified")


def main() raises:
    print("============================================================")
    print("Gemma 4 Audio Phase 4 Decoder batch.embd + PLE Tests")
    print("============================================================")
    test_gemma4_embd_vs_token0_and_ple_pad()
    test_gemma4_mixed_prefill_llama_decode()
    print("All Gemma 4 Audio Phase 4 tests passed! ✓")

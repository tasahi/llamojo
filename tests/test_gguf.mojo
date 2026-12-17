""" Unit tests for Phase 1 GGUF v3 parser, quantization types, and mmap tensor binding."""

from std.testing import assert_true, assert_equal, assert_almost_equal
from llamojo import (
    GGUFValueType,
    GGMLType,
    ggml_type_size,
    ggml_block_size,
    ggml_type_size_in_bytes,
    ggml_type_name,
    f16_to_f32,
    bf16_to_f32,
    GGUFValue,
    GGUFFP32Tensor,
    gguf_load_from_file,
    gguf_write_fp32_model,
    write_synthetic_gguf,
    free_matrix,
)
from std.collections import Dict
from std.memory.alloc import unsafe_alloc

def test_ggml_types_and_sizes() raises:
    print("Testing GGMLType block sizes and byte calculations...")
    assert_equal(ggml_type_size(GGMLType.F32), UInt64(4))
    assert_equal(ggml_block_size(GGMLType.F32), UInt64(1))
    assert_equal(ggml_type_size_in_bytes(GGMLType.F32, 1024), UInt64(4096))

    assert_equal(ggml_type_size(GGMLType.F16), UInt64(2))
    assert_equal(ggml_block_size(GGMLType.F16), UInt64(1))

    assert_equal(ggml_type_size(GGMLType.Q4_0), UInt64(18))
    assert_equal(ggml_block_size(GGMLType.Q4_0), UInt64(32))
    assert_equal(ggml_type_size_in_bytes(GGMLType.Q4_0, 320), UInt64(180))

    assert_equal(ggml_type_size(GGMLType.Q5_0), UInt64(22))
    assert_equal(ggml_block_size(GGMLType.Q5_0), UInt64(32))

    assert_equal(ggml_type_size(GGMLType.Q8_0), UInt64(34))
    assert_equal(ggml_block_size(GGMLType.Q8_0), UInt64(32))
    assert_equal(ggml_type_size_in_bytes(GGMLType.Q8_0, 64), UInt64(68))

    assert_equal(ggml_type_size(GGMLType.Q4_K), UInt64(144))
    assert_equal(ggml_block_size(GGMLType.Q4_K), UInt64(256))

    assert_equal(ggml_type_size(GGMLType.Q5_K), UInt64(176))
    assert_equal(ggml_block_size(GGMLType.Q5_K), UInt64(256))

    assert_equal(ggml_type_size(GGMLType.Q6_K), UInt64(210))
    assert_equal(ggml_block_size(GGMLType.Q6_K), UInt64(256))

    assert_equal(ggml_type_size(GGMLType.MXFP4), UInt64(17))
    assert_equal(ggml_block_size(GGMLType.MXFP4), UInt64(32))

    assert_equal(ggml_type_name(GGMLType.Q4_K), "Q4_K")
    assert_equal(ggml_type_name(GGMLType.Q8_0), "Q8_0")
    print("  ✓ GGMLType sizes verified")

def test_f16_and_bf16_conversions() raises:
    print("Testing F16 and BF16 -> F32 conversions...")
    # IEEE 754 float16: 0x3C00 = 1.0, 0xC000 = -2.0, 0x3800 = 0.5, 0x0000 = 0.0
    assert_almost_equal(f16_to_f32(UInt16(0x3C00)), Float32(1.0), atol=1e-5)
    assert_almost_equal(f16_to_f32(UInt16(0xC000)), Float32(-2.0), atol=1e-5)
    assert_almost_equal(f16_to_f32(UInt16(0x3800)), Float32(0.5), atol=1e-5)
    assert_almost_equal(f16_to_f32(UInt16(0x0000)), Float32(0.0), atol=1e-5)

    # BFloat16: 0x3F80 = 1.0, 0xC000 = -2.0
    assert_almost_equal(bf16_to_f32(UInt16(0x3F80)), Float32(1.0), atol=1e-5)
    assert_almost_equal(bf16_to_f32(UInt16(0xC000)), Float32(-2.0), atol=1e-5)
    print("  ✓ F16 and BF16 conversions verified")

def test_gguf_mmap_and_heap_loader() raises:
    print("Testing GGUF v3 writer, zero-copy mmap loader, and llama2.Matrix view...")
    var test_path = "/tmp/llamojo_phase1_test.gguf"
    write_synthetic_gguf(
        test_path,
        arch="llama",
        name="phase1-unit-test",
        hidden_dim=64,
        intermediate_dim=128,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        vocab_size=32,
    )

    # 1. Load via POSIX mmap (use_mmap = True)
    var ctx = gguf_load_from_file(test_path, use_mmap=True, check_tensors=True)
    assert_true(ctx.is_mmapped)
    assert_equal(ctx.version, UInt32(3))
    assert_equal(ctx.get_string("general.architecture"), "llama")
    assert_equal(ctx.get_string("general.name"), "phase1-unit-test")
    assert_equal(ctx.get_int("llama.embedding_length"), 64)
    assert_equal(ctx.get_int("llama.feed_forward_length"), 128)
    assert_equal(ctx.get_int("llama.attention.head_count"), 4)
    assert_equal(ctx.get_int("llama.attention.head_count_kv"), 2)
    assert_equal(ctx.get_int("llama.block_count"), 2)
    assert_almost_equal(ctx.get_float("llama.attention.layer_norm_rms_epsilon"), Float32(1e-5), atol=1e-7)

    var cfg = ctx.build_model_config()
    assert_equal(cfg.vocab_size, 32)
    assert_equal(cfg.head_dim, 16)
    assert_equal(len(ctx.tensors), 3)

    # Verify non-owning llama2.Matrix view over mmap-bound token_embd.weight
    var t_embd = ctx.get_tensor("token_embd.weight")
    assert_equal(t_embd.n_elements, UInt64(64 * 32))
    var mat = t_embd.as_matrix()
    assert_equal(mat.allocated, 0)  # Zero-copy non-owning view!
    assert_equal(mat.dim(0), 32)
    assert_equal(mat.dim(1), 64)
    assert_almost_equal(mat[0], Float32(0.25), atol=1e-5)
    assert_almost_equal(mat[1], Float32(0.50), atol=1e-5)
    assert_almost_equal(mat[0, 3], Float32(1.00), atol=1e-5)

    # Verify norm tensor
    var t_norm = ctx.get_tensor("blk.0.attn_norm.weight")
    var norm_mat = t_norm.as_matrix()
    assert_almost_equal(norm_mat[0], Float32(1.0), atol=1e-5)
    assert_almost_equal(norm_mat[63], Float32(1.0), atol=1e-5)

    ctx.free()

    # 2. Load via heap fallback (use_mmap = False)
    var ctx_heap = gguf_load_from_file(test_path, use_mmap=False, check_tensors=True)
    assert_true(not ctx_heap.is_mmapped)
    var t_embd_heap = ctx_heap.get_tensor("token_embd.weight")
    var mat_heap = t_embd_heap.as_matrix()
    assert_almost_equal(mat_heap[0, 3], Float32(1.00), atol=1e-5)
    ctx_heap.free()
    print("  ✓ GGUF v3 mmap & heap loader verified")

def test_gguf_write_fp32_model_roundtrip() raises:
    var out_path = "/tmp/llamojo_test_fp32_writer.gguf"
    var meta = Dict[String, GGUFValue]()
    meta["general.architecture"] = GGUFValue.from_string("llama")
    meta["general.name"] = GGUFValue.from_string("smollm2-fp32-roundtrip")
    meta["llama.embedding_length"] = GGUFValue.from_int(GGUFValueType.UINT32, 4)
    meta["llama.rope.freq_base"] = GGUFValue.from_float(GGUFValueType.FLOAT32, 100000.0)
    meta["tokenizer.ggml.add_bos_token"] = GGUFValue.from_bool(False)

    var tok_val = GGUFValue()
    tok_val.vtype = GGUFValueType.ARRAY
    tok_val.arr_type = GGUFValueType.STRING
    tok_val.str_arr.append("<|endoftext|>")
    tok_val.str_arr.append("hello")
    meta["tokenizer.ggml.tokens"] = tok_val^

    var tt_val = GGUFValue()
    tt_val.vtype = GGUFValueType.ARRAY
    tt_val.arr_type = GGUFValueType.INT32
    tt_val.int_arr.append(3)
    tt_val.int_arr.append(1)
    meta["tokenizer.ggml.token_type"] = tt_val^

    var w0 = unsafe_alloc[Float32](8)
    for i in range(8):
        w0[unsafe_offset=i] = Float32(i + 1) * 0.5
    var w1 = unsafe_alloc[Float32](4)
    for i in range(4):
        w1[unsafe_offset=i] = Float32(10 + i)

    var d0 = List[UInt64]()
    d0.append(4)
    d0.append(2)
    var d1 = List[UInt64]()
    d1.append(4)

    var tensors = List[GGUFFP32Tensor]()
    tensors.append(GGUFFP32Tensor("token_embd.weight", d0^, w0))
    tensors.append(GGUFFP32Tensor("output_norm.weight", d1^, w1))

    gguf_write_fp32_model(out_path, meta, tensors)
    w0.unsafe_free()
    w1.unsafe_free()

    var ctx = gguf_load_from_file(out_path, use_mmap=True, check_tensors=True)
    assert_equal(ctx.get_string("general.architecture"), "llama")
    assert_equal(ctx.get_string("general.name"), "smollm2-fp32-roundtrip")
    assert_equal(ctx.get_int("llama.embedding_length"), 4)
    assert_almost_equal(ctx.get_float("llama.rope.freq_base"), Float32(100000.0), atol=1e-4)
    assert_true(not ctx.get_bool("tokenizer.ggml.add_bos_token", True))

    var t0 = ctx.get_tensor("token_embd.weight").as_matrix()
    assert_almost_equal(t0[0], Float32(0.5), atol=1e-6)
    assert_almost_equal(t0[7], Float32(4.0), atol=1e-6)
    var t1 = ctx.get_tensor("output_norm.weight").as_matrix()
    assert_almost_equal(t1[0], Float32(10.0), atol=1e-6)
    assert_almost_equal(t1[3], Float32(13.0), atol=1e-6)
    ctx.free()
    print("  ✓ GGUF v3 FP32 writer round-trip verified")

def test_rope_layout_metadata() raises:
    """ `rope_type` must follow the Q/K layout keys written by ggojo and convert.py."""
    var path = "/tmp/llamojo_test_rope_layout.gguf"
    var w = unsafe_alloc[Float32](4)
    for i in range(4):
        w[unsafe_offset=i] = 1.0

    # 0: no key (standard GGUF), 1: integer key = 2, 2: layout string only, 3: integer key = 0
    var expected: List[Int32] = [0, 2, 2, 0]
    for i in range(4):
        var meta = Dict[String, GGUFValue]()
        meta["general.architecture"] = GGUFValue.from_string("llama")
        if i == 1:
            meta["llama.rope.type"] = GGUFValue.from_int(GGUFValueType.INT32, 2)
        elif i == 2:
            meta["general.rope_layout"] = GGUFValue.from_string("neox")
        elif i == 3:
            meta["llama.rope.type"] = GGUFValue.from_int(GGUFValueType.INT32, 0)
        var dims: List[UInt64] = [4]
        var tensors = List[GGUFFP32Tensor]()
        tensors.append(GGUFFP32Tensor("output_norm.weight", dims^, w))
        gguf_write_fp32_model(path, meta, tensors)
        var ctx = gguf_load_from_file(path, use_mmap=False, check_tensors=True)
        assert_equal(ctx.build_model_config().rope_type, expected[i])
        ctx.free()
    w.unsafe_free()
    print("  ✓ RoPE layout metadata is loaded into ModelConfig")

def main() raises:
    print("============================================================")
    print("Running Phase 1 GGUF & Type Tests")
    print("============================================================")
    test_ggml_types_and_sizes()
    test_f16_and_bf16_conversions()
    test_gguf_mmap_and_heap_loader()
    test_gguf_write_fp32_model_roundtrip()
    test_rope_layout_metadata()
    print("All GGUF tests passed! ✓")


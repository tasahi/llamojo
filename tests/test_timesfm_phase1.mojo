""" Phase 1 Unit Tests: TimesFM 2.5 GGUF v3 Metadata Parsing and Tensor Weight Binding."""

from std.testing import assert_true, assert_equal, assert_almost_equal
from std.ffi import external_call

from llamojo import (
    gguf_load_from_file,
    GGMLType,
    TimesFMConfig,
    TimesFMModelWeights,
    load_timesfm_weights,
)
from llamojo.gguf import _cstr_alloc


def test_timesfm_config_defaults() raises:
    """ Verify `TimesFMConfig` defaults match TimesFM 2.5 (200M)."""
    print("  Testing TimesFMConfig default initialization...")
    var cfg = TimesFMConfig()
    assert_equal(cfg.arch, "timesfm")
    assert_equal(cfg.context_length, 16384)
    assert_equal(cfg.patch_length, 32)
    assert_equal(cfg.horizon_length, 128)
    assert_equal(cfg.quantile_horizon_length, 1024)
    assert_equal(cfg.hidden_size, 1280)
    assert_equal(cfg.intermediate_size, 1280)
    assert_equal(cfg.num_hidden_layers, 20)
    assert_equal(cfg.num_attention_heads, 16)
    assert_equal(cfg.head_dim, 80)
    assert_almost_equal(cfg.rms_norm_eps, 1e-6, atol=1e-9)
    assert_equal(cfg.num_quantiles(), 9)
    assert_equal(cfg.output_channels(), 10)
    assert_almost_equal(cfg.quantiles[0], 0.1, atol=1e-5)
    assert_almost_equal(cfg.quantiles[4], 0.5, atol=1e-5)
    assert_almost_equal(cfg.quantiles[8], 0.9, atol=1e-5)
    print("    ✓ Default TimesFMConfig values verified.")


def test_timesfm_gguf_loading() raises:
    """ Verify synthetic TimesFM GGUF generation, metadata parsing, and zero-copy weight binding."""
    var f32_path = "/tmp/timesfm_synthetic_f32.gguf"
    var q8_path = "/tmp/timesfm_synthetic_q8_0.gguf"

    var cmd_f32 = _cstr_alloc(
        "python tools/convert_timesfm_to_gguf.py --synthetic --out " + f32_path + " > /dev/null 2>&1"
    )
    var rc1 = external_call["system", Int32](cmd_f32)
    cmd_f32.unsafe_free()
    assert_equal(rc1, 0)

    var cmd_q8 = _cstr_alloc(
        "python tools/convert_timesfm_to_gguf.py --synthetic --precision q8_0 --out " + q8_path + " > /dev/null 2>&1"
    )
    var rc2 = external_call["system", Int32](cmd_q8)
    cmd_q8.unsafe_free()
    assert_equal(rc2, 0)

    # 1. Validate F32 GGUF
    var ctx = gguf_load_from_file(f32_path, use_mmap=True)
    assert_true(ctx.version >= 2)
    assert_equal(ctx.get_string("general.architecture", ""), "timesfm")

    var cfg = TimesFMConfig.from_gguf(ctx)
    assert_equal(cfg.arch, "timesfm")
    assert_equal(cfg.hidden_size, 64)
    assert_equal(cfg.intermediate_size, 64)
    assert_equal(cfg.num_hidden_layers, 2)
    assert_equal(cfg.num_attention_heads, 2)
    assert_equal(cfg.head_dim, 32)
    assert_equal(cfg.patch_length, 32)
    assert_equal(cfg.horizon_length, 128)
    assert_equal(cfg.quantile_horizon_length, 256)
    assert_equal(cfg.context_length, 512)
    assert_equal(cfg.num_quantiles(), 9)

    var weights = load_timesfm_weights(ctx, cfg)
    assert_equal(weights.n_tensors, 34)
    assert_equal(len(weights.layers), 2)
    assert_true(Int(weights.tokenizer.hidden_w) != 0)
    assert_true(Int(weights.tokenizer.output_w) != 0)
    assert_true(Int(weights.tokenizer.residual_w) != 0)
    assert_true(Int(weights.layers[0].attn.qkv_w) != 0)
    assert_true(Int(weights.layers[0].attn.per_dim_scale_w) != 0)
    assert_true(Int(weights.layers[1].ff0_w) != 0)
    assert_true(Int(weights.head_point.output_w) != 0)
    assert_true(Int(weights.head_quantiles.output_w) != 0)

    # 2. Validate Q8_0 GGUF
    var ctx_q8 = gguf_load_from_file(q8_path, use_mmap=True)
    var cfg_q8 = TimesFMConfig.from_gguf(ctx_q8)
    var w_q8 = load_timesfm_weights(ctx_q8, cfg_q8)
    assert_equal(w_q8.n_tensors, 34)
    assert_equal(w_q8.layers[0].attn.dtype_qkv, GGMLType.Q8_0)
    assert_equal(w_q8.layers[0].dtype_ff0, GGMLType.Q8_0)
    assert_equal(w_q8.head_point.dtype_output, GGMLType.Q8_0)
    print("    ✓ TimesFM F32 & Q8_0 GGUF loading and tensor binding verified (34 tensors).")


def main() raises:
    print("=== Running Phase 1 TimesFM GGUF & Loader Tests ===")
    test_timesfm_config_defaults()
    test_timesfm_gguf_loading()
    print("=== All Phase 1 TimesFM Tests Passed! ===")

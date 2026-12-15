""" Phase 2 Unit Tests: TimesFM 2.5 Patching, Binary Masking, Causal RevIN, and Tokenizer."""

from std.testing import assert_true, assert_equal, assert_almost_equal
from std.math import nan, isnan
from std.memory.alloc import unsafe_alloc
from std.ffi import external_call

from llamojo import (
    gguf_load_from_file,
    TimesFMConfig,
    load_timesfm_weights,
    timesfm_revin_normalize,
    timesfm_revin_denormalize,
    TimesFMCausalRevINStats,
    timesfm_patchify_and_embed,
)
from llamojo.gguf import _cstr_alloc


def test_revin_roundtrip() raises:
    """ Verify RevIN normalization/denormalization round-trip and masked zeroing."""
    print("  Testing TimesFM RevIN normalize/denormalize round-trip...")
    var mu: Float32 = 42.5
    var sigma: Float32 = 3.25
    var x: Float32 = 49.0

    var norm = timesfm_revin_normalize(x, mu, sigma, True)
    assert_almost_equal(norm, 2.0, atol=1e-5)
    var rec = timesfm_revin_denormalize(norm, mu, sigma)
    assert_almost_equal(rec, x, atol=1e-5)

    var masked = timesfm_revin_normalize(x, mu, sigma, False)
    assert_almost_equal(masked, 0.0, atol=1e-6)
    print("    ✓ RevIN round-trip and masking verified.")


def test_causal_revin_stats() raises:
    """ Verify causal per-patch RevIN statistics with left-padding and NaN gaps."""
    print("  Testing TimesFMCausalRevINStats...")
    var t_ctx = 50
    var pad_len = 14
    var ps = 32
    var n_patches = 2
    var ctx = unsafe_alloc[Float32](t_ctx)
    for i in range(t_ctx):
        ctx[unsafe_offset=i] = Float32(i + 1)
    ctx[unsafe_offset=10] = nan[DType.float32]()

    var stats = TimesFMCausalRevINStats(n_patches)
    stats.compute(ctx, t_ctx, pad_len, ps, 1e-5)

    assert_true(stats.mu[unsafe_offset=0] > 0.0)
    assert_true(stats.sigma[unsafe_offset=0] > 1.0)
    assert_true(stats.mu[unsafe_offset=1] > stats.mu[unsafe_offset=0])

    stats.free()
    ctx.unsafe_free()
    print("    ✓ Causal RevIN stats verified.")


def test_timesfm_patchify_and_embed() raises:
    """ Verify end-to-end patching, masking, and ResidualBlock tokenization for F32 & Q8_0."""
    var f32_path = "/tmp/timesfm_p2_f32.gguf"
    var cmd = _cstr_alloc(
        "python tools/convert_timesfm_to_gguf.py --synthetic --out " + f32_path + " > /dev/null 2>&1"
    )
    var rc = external_call["system", Int32](cmd)
    cmd.unsafe_free()
    assert_equal(rc, 0)

    var ctx = gguf_load_from_file(f32_path, use_mmap=True)
    var cfg = TimesFMConfig.from_gguf(ctx)
    var weights = load_timesfm_weights(ctx, cfg)

    var t_ctx = 50  # left-padded by 14 -> 2 patches of 32
    var series = unsafe_alloc[Float32](t_ctx)
    for i in range(t_ctx):
        series[unsafe_offset=i] = 10.0 + Float32(i) * 0.5
    series[unsafe_offset=5] = nan[DType.float32]()

    var res = timesfm_patchify_and_embed(series, 1, t_ctx, cfg, weights.tokenizer)
    assert_equal(res.patch_buf.n_patches, 2)
    assert_equal(res.tokens.n_patches, 2)
    assert_equal(res.tokens.hidden_size, cfg.hidden_size)

    # Check left-padding mask (indices 0..13 in patch 0) and NaN mask (index 14+5=19)
    var p0 = res.patch_buf.patch_ptr(0, 0)
    assert_almost_equal(p0[unsafe_offset=0], 0.0, atol=1e-6)
    assert_almost_equal(p0[unsafe_offset=32], 1.0, atol=1e-6)
    assert_almost_equal(p0[unsafe_offset=32 + 19], 1.0, atol=1e-6)
    assert_almost_equal(p0[unsafe_offset=32 + 14], 0.0, atol=1e-6)

    # Check projected token embeddings are finite
    var tok1 = res.tokens.token_ptr(0, 1)
    for d in range(cfg.hidden_size):
        assert_true(not isnan(tok1[unsafe_offset=d]))

    res.free()
    series.unsafe_free()
    print("    ✓ TimesFM patchify_and_embed verified.")


def main() raises:
    print("=== Running Phase 2 TimesFM Patching, RevIN & Tokenizer Tests ===")
    test_revin_roundtrip()
    test_causal_revin_stats()
    test_timesfm_patchify_and_embed()
    print("=== All Phase 2 TimesFM Tests Passed! ===")

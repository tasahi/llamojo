""" Phase 4 Unit Tests: TimesFM 2.5 Forecaster API, 128-Step Rollout & Causal Imputation."""

from std.testing import assert_true, assert_equal
from std.math import nan, isnan, isinf
from std.memory.alloc import unsafe_alloc
from std.ffi import external_call

from llamojo import TimesFMForecaster
from llamojo.gguf import _cstr_alloc


def test_timesfm_single_and_multi_chunk_forecast() raises:
    """ Verify single-chunk (<=128) and multi-chunk (>128) batched TimesFM forecasting."""
    print("  Testing TimesFMForecaster single-chunk & multi-chunk rollout...")
    var path = "/tmp/timesfm_p4_f32.gguf"
    var cmd = _cstr_alloc("python tools/convert_timesfm_to_gguf.py --synthetic --out " + path + " > /dev/null 2>&1")
    assert_equal(external_call["system", Int32](cmd), 0)
    cmd.unsafe_free()

    var forecaster = TimesFMForecaster.from_gguf(path, max_patches=64)

    var bs = 2
    var t_ctx = 64
    var ctx = unsafe_alloc[Float32](bs * t_ctx)
    for b in range(bs):
        for t in range(t_ctx):
            ctx[unsafe_offset=b * t_ctx + t] = Float32(10 * (b + 1)) + Float32(t) * 0.1

    # 1. Single-chunk (48 <= 128)
    var f48 = forecaster.forecast(ctx, t_context=t_ctx, prediction_length=48, batch_size=bs)
    assert_equal(f48.batch_size, 2)
    assert_equal(f48.horizon, 48)
    assert_equal(f48.n_channels, 10)
    for b in range(bs):
        for h in range(48):
            var p = f48.point(b, h)
            var m = f48.median(b, h)
            var q10 = f48.quantile(b, h, 0.1)
            var q90 = f48.quantile(b, h, 0.9)
            assert_true(not isnan(p) and not isinf(p))
            assert_true(not isnan(m) and not isinf(m))
            assert_true(not isnan(q10) and not isnan(q90))
    f48.free()

    # 2. Multi-chunk autoregressive rollout (200 > 128) with & without continuous quantile head
    var f200 = forecaster.forecast(ctx, t_context=t_ctx, prediction_length=200, batch_size=bs, use_continuous_quantile_head=True)
    var f200_pt = forecaster.forecast(ctx, t_context=t_ctx, prediction_length=200, batch_size=bs, use_continuous_quantile_head=False)
    assert_equal(f200.horizon, 200)
    var diff_found = False
    for b in range(bs):
        for h in range(200):
            var p = f200.point(b, h)
            var q10 = f200.quantile(b, h, 0.1)
            assert_true(not isnan(p) and not isinf(p))
            assert_true(not isnan(q10) and not isinf(q10))
            if q10 != f200_pt.quantile(b, h, 0.1):
                diff_found = True
    assert_true(diff_found)
    f200.free()
    f200_pt.free()

    ctx.unsafe_free()
    forecaster.free()
    print("    ✓ Single-chunk and 200-step multi-chunk rollout verified.")


def test_timesfm_causal_imputation() raises:
    """ Verify causal imputation fills leading and interior NaN gaps while preserving observed points."""
    print("  Testing TimesFMForecaster causal imputation...")
    var path = "/tmp/timesfm_p4_f32.gguf"
    var forecaster = TimesFMForecaster.from_gguf(path, max_patches=64)

    var t_total = 64
    var data = unsafe_alloc[Float32](t_total)
    for t in range(t_total):
        data[unsafe_offset=t] = 50.0 + Float32(t) * 0.25

    # Leading gap [0..3) and interior gap [30..36)
    for t in range(3):
        data[unsafe_offset=t] = nan[DType.float32]()
    for t in range(30, 36):
        data[unsafe_offset=t] = nan[DType.float32]()

    forecaster.impute(data, t_total=t_total, batch_size=1)

    for t in range(t_total):
        assert_true(not isnan(data[unsafe_offset=t]) and not isinf(data[unsafe_offset=t]))

    # Observed point outside gaps must remain exact
    assert_true(data[unsafe_offset=10] == 52.5)
    assert_true(data[unsafe_offset=40] == 60.0)

    data.unsafe_free()
    forecaster.free()
    print("    ✓ Causal imputation verified.")


def main() raises:
    print("=== Running Phase 4 TimesFM Forecaster & Imputation Tests ===")
    test_timesfm_single_and_multi_chunk_forecast()
    test_timesfm_causal_imputation()
    print("=== All Phase 4 TimesFM Tests Passed! ===")

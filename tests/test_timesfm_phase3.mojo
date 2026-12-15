""" Phase 3 Unit Tests: TimesFM 2.5 Decoder Backbone, Attention, FFN & Output Heads."""

from std.testing import assert_true, assert_equal
from std.math import isnan, isinf
from std.memory.alloc import unsafe_alloc
from std.ffi import external_call

from llamojo import (
    gguf_load_from_file,
    TimesFMConfig,
    TimesFMState,
    load_timesfm_weights,
    timesfm_patchify_and_embed,
    forward_timesfm,
)
from llamojo.gguf import _cstr_alloc


def _run_forward_check(path: String) raises:
    """ Load a synthetic TimesFM GGUF and verify finite point and quantile forward outputs."""
    var ctx = gguf_load_from_file(path, use_mmap=True)
    var cfg = TimesFMConfig.from_gguf(ctx)
    var weights = load_timesfm_weights(ctx, cfg)

    var t_ctx = 64
    var series = unsafe_alloc[Float32](t_ctx)
    for i in range(t_ctx):
        series[unsafe_offset=i] = 25.0 + Float32(i) * 0.2

    var prep = timesfm_patchify_and_embed(series, 1, t_ctx, cfg, weights.tokenizer)
    var state = TimesFMState(cfg, max_patches=prep.tokens.n_patches)

    var pt_dim = cfg.horizon_length * cfg.output_channels()
    var q_dim = cfg.quantile_horizon_length * cfg.output_channels()
    var out_pt = unsafe_alloc[Float32](pt_dim)
    var out_q = unsafe_alloc[Float32](q_dim)

    forward_timesfm(weights, prep.tokens, prep.patch_buf, cfg, out_pt, out_q, state)

    for i in range(pt_dim):
        assert_true(not isnan(out_pt[unsafe_offset=i]) and not isinf(out_pt[unsafe_offset=i]))
    for i in range(q_dim):
        assert_true(not isnan(out_q[unsafe_offset=i]) and not isinf(out_q[unsafe_offset=i]))

    print("    Sample point[0]=", out_pt[unsafe_offset=0], " quantile[0]=", out_q[unsafe_offset=0])

    out_pt.unsafe_free()
    out_q.unsafe_free()
    state.free()
    prep.free()
    series.unsafe_free()


def test_timesfm_forward_f32_and_q8() raises:
    """ Verify `forward_timesfm` on both F32 and Q8_0 synthetic GGUF models."""
    print("  Testing TimesFM Phase 3 forward pass (F32 & Q8_0)...")
    var f32_path = "/tmp/timesfm_p3_f32.gguf"
    var q8_path = "/tmp/timesfm_p3_q8_0.gguf"

    var c1 = _cstr_alloc("python tools/convert_timesfm_to_gguf.py --synthetic --out " + f32_path + " > /dev/null 2>&1")
    assert_equal(external_call["system", Int32](c1), 0)
    c1.unsafe_free()

    var c2 = _cstr_alloc("python tools/convert_timesfm_to_gguf.py --synthetic --precision q8_0 --out " + q8_path + " > /dev/null 2>&1")
    assert_equal(external_call["system", Int32](c2), 0)
    c2.unsafe_free()

    _run_forward_check(f32_path)
    _run_forward_check(q8_path)
    print("    ✓ TimesFM Phase 3 forward pass verified.")


def main() raises:
    print("=== Running Phase 3 TimesFM Decoder & Head Tests ===")
    test_timesfm_forward_f32_and_q8()
    print("=== All Phase 3 TimesFM Tests Passed! ===")

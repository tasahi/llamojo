""" Public TimesFM 2.5 Forecasting & Causal Imputation API (`src/llamojo/timesfm/forecast.mojo`)."""

from std.collections import List
from std.math import isnan
from std.memory import unsafe_memset_zero
from std.memory.alloc import unsafe_alloc

from ..types import null_ptr
from ..gguf import GGUFContext, gguf_load_from_file
from ..backend.kernels_quant import FloatPtr
from .config import TimesFMConfig
from .loader import TimesFMModelWeights, load_timesfm_weights
from .patch import timesfm_patchify_and_embed
from .model import TimesFMState, forward_timesfm


struct TimesFMForecastResult(Movable):
    """ Output container for TimesFM forecasts of shape `(batch_size, horizon, n_channels)`.\n
    Channel 0 is the point forecast; channels `1..num_quantiles` correspond to `quantiles` (`0.1..0.9`).
    """
    var batch_size: Int
    var horizon: Int
    var n_channels: Int
    var quantiles: List[Float32]
    var data: FloatPtr

    def __init__(out self, batch_size: Int, horizon: Int, config: TimesFMConfig):
        """ Allocate forecast result buffer."""
        self.batch_size = batch_size
        self.horizon = horizon
        self.n_channels = config.output_channels()
        self.quantiles = List[Float32]()
        for i in range(len(config.quantiles)):
            self.quantiles.append(config.quantiles[i])

        var total = batch_size * horizon * self.n_channels
        self.data = unsafe_alloc[Float32](total)
        unsafe_memset_zero(self.data, total)

    def free(mut self):
        """ Free underlying forecast data buffer."""
        if Int(self.data) != 0:
            self.data.unsafe_free()
            self.data = null_ptr[Float32]()

    @always_inline
    def get(self, b: Int, h: Int, c: Int) -> Float32:
        """ Return value at `(b, h, c)`."""
        return self.data[unsafe_offset=(b * self.horizon + h) * self.n_channels + c]

    @always_inline
    def set(mut self, b: Int, h: Int, c: Int, val: Float32):
        """ Set value at `(b, h, c)`."""
        self.data[unsafe_offset=(b * self.horizon + h) * self.n_channels + c] = val

    @always_inline
    def point(self, b: Int, h: Int) -> Float32:
        """ Return the point forecast (channel 0) at `(b, h)`."""
        return self.get(b, h, 0)

    @always_inline
    def median(self, b: Int, h: Int) -> Float32:
        """ Return the median forecast (`q = 0.50`, channel `1 + len(quantiles) // 2`)."""
        var mid = 1 + (len(self.quantiles) // 2)
        return self.get(b, h, mid)

    def quantile(self, b: Int, h: Int, q: Float32) -> Float32:
        """ Return or linearly interpolate the forecast at probability level `q`."""
        var n_q = len(self.quantiles)
        if n_q == 0:
            return self.point(b, h)
        if q <= self.quantiles[0]:
            return self.get(b, h, 1)
        if q >= self.quantiles[n_q - 1]:
            return self.get(b, h, n_q)

        for i in range(n_q - 1):
            var k0 = self.quantiles[i]
            var k1 = self.quantiles[i + 1]
            if q >= k0 and q <= k1:
                var v0 = self.get(b, h, 1 + i)
                var v1 = self.get(b, h, 1 + i + 1)
                var t = (q - k0) / (k1 - k0)
                return v0 + t * (v1 - v0)

        return self.median(b, h)


struct TimesFMForecaster(Movable):
    """ High-level forecaster handle for Google TimesFM 2.5 models."""
    var ctx: GGUFContext
    var config: TimesFMConfig
    var weights: TimesFMModelWeights
    var state: TimesFMState

    def __init__(out self, path: String, max_patches: Int = 128) raises:
        """ Load TimesFM 2.5 GGUF model and pre-allocate inference scratchpad."""
        self.ctx = gguf_load_from_file(path, use_mmap=True)
        self.config = TimesFMConfig.from_gguf(self.ctx)
        self.weights = load_timesfm_weights(self.ctx, self.config)
        self.state = TimesFMState(self.config, max_patches=max_patches)

    @staticmethod
    def from_gguf(path: String, max_patches: Int = 128) raises -> Self:
        """ Load a `TimesFMForecaster` directly from a GGUF file path."""
        return Self(path, max_patches=max_patches)

    def free(mut self):
        """ Release pre-allocated `TimesFMState` scratchpad buffers."""
        self.state.free()

    def forecast( mut self,
            context: FloatPtr,
            t_context: Int,
            prediction_length: Int,
            batch_size: Int = 1,
            use_continuous_quantile_head: Bool = True,
        ) raises -> TimesFMForecastResult:
        """ Run zero-shot forecast with automatic 128-step autoregressive patch rollout."""
        var horizon_step = self.config.horizon_length
        var q_horizon = self.config.quantile_horizon_length
        var n_ch = self.config.output_channels()
        var pt_dim = horizon_step * n_ch
        var q_dim = q_horizon * n_ch
        var result = TimesFMForecastResult(batch_size, prediction_length, self.config)

        var total_cap = t_context + prediction_length
        var roll_ctx = unsafe_alloc[Float32](batch_size * total_cap)
        for b in range(batch_size):
            var dst_base = b * total_cap
            var src_base = b * t_context
            for t in range(t_context):
                roll_ctx[unsafe_offset=dst_base + t] = context[unsafe_offset=src_base + t]

        var out_pt = unsafe_alloc[Float32](batch_size * pt_dim)
        var out_q = null_ptr[Float32]()
        if use_continuous_quantile_head and q_horizon > 0:
            out_q = unsafe_alloc[Float32](batch_size * q_dim)
        var offset = 0

        while offset < prediction_length:
            var cur_t_ctx = t_context + offset
            var step_h = min(horizon_step, prediction_length - offset)

            var sub_ctx = unsafe_alloc[Float32](batch_size * cur_t_ctx)
            for b in range(batch_size):
                var src_base = b * total_cap
                var dst_base = b * cur_t_ctx
                for t in range(cur_t_ctx):
                    sub_ctx[unsafe_offset=dst_base + t] = roll_ctx[unsafe_offset=src_base + t]

            var prep = timesfm_patchify_and_embed(
                sub_ctx, batch_size, cur_t_ctx, self.config, self.weights.tokenizer
            )
            if prep.tokens.n_patches > self.state.max_patches:
                var new_max = prep.tokens.n_patches
                self.state.free()
                self.state = TimesFMState(self.config, max_patches=new_max)

            var q_arg = out_q if offset == 0 else null_ptr[Float32]()
            forward_timesfm(
                self.weights,
                prep.tokens,
                prep.patch_buf,
                self.config,
                out_pt,
                q_arg,
                self.state,
            )

            for b in range(batch_size):
                var pt_base = b * pt_dim
                var roll_base = b * total_cap
                for h in range(step_h):
                    for c in range(n_ch):
                        var val = out_pt[unsafe_offset=pt_base + h * n_ch + c]
                        result.set(b, offset + h, c, val)
                    if offset + step_h < prediction_length:
                        roll_ctx[unsafe_offset=roll_base + cur_t_ctx + h] = out_pt[
                            unsafe_offset=pt_base + h * n_ch
                        ]

            prep.free()
            sub_ctx.unsafe_free()
            offset += step_h

        if Int(out_q) != 0:
            var q_apply_h = min(prediction_length, q_horizon)
            var mid_ch = 1 + (len(self.config.quantiles) // 2)
            for b in range(batch_size):
                var q_base = b * q_dim
                for h in range(q_apply_h):
                    var pt_val = result.point(b, h)
                    var q_mid = out_q[unsafe_offset=q_base + h * n_ch + mid_ch]
                    for c in range(1, n_ch):
                        var spread = out_q[unsafe_offset=q_base + h * n_ch + c] - q_mid
                        result.set(b, h, c, pt_val + spread)
            out_q.unsafe_free()

        out_pt.unsafe_free()
        roll_ctx.unsafe_free()
        return result^

    def impute(mut self, data: FloatPtr, t_total: Int, batch_size: Int = 1) raises:
        """ Perform in-place causal missing-data imputation across `NaN` gaps."""
        for b in range(batch_size):
            var series_ptr = data.unsafe_offset(b * t_total)
            var t = 0
            while t < t_total:
                if isnan(series_ptr[unsafe_offset=t]):
                    var gap_start = t
                    while t < t_total and isnan(series_ptr[unsafe_offset=t]):
                        t += 1
                    var gap_end = t
                    var gap_len = gap_end - gap_start

                    if gap_start > 0:
                        var f_res = self.forecast(
                            context=series_ptr,
                            t_context=gap_start,
                            prediction_length=gap_len,
                            batch_size=1,
                        )
                        for h in range(gap_len):
                            series_ptr[unsafe_offset=gap_start + h] = f_res.point(0, h)
                        f_res.free()
                    else:
                        var next_obs: Float32 = 0.0
                        if gap_end < t_total and not isnan(series_ptr[unsafe_offset=gap_end]):
                            next_obs = series_ptr[unsafe_offset=gap_end]
                        for h in range(gap_len):
                            series_ptr[unsafe_offset=gap_start + h] = next_obs
                else:
                    t += 1

# Phase 4: TimesFM 2.5 Forecaster API, 128-Step Rollout & Imputation

## 1. Overview

Phase 4 implements the high-level forecasting and causal imputation API for **TimesFM 2.5 (200M)** in [`src/llamojo/timesfm/forecast.mojo`](../../src/llamojo/timesfm/forecast.mojo).

### Key Components
1. **`TimesFMForecastResult`**:
   - Stores `(batch_size, horizon, n_channels)` outputs where channel `0` is the point forecast and channels `1..9` are quantiles `[0.1..0.9]`.
   - Provides `.point(b, h)`, `.median(b, h)`, and `.quantile(b, h, q)` linear interpolation.
2. **`TimesFMForecaster`**:
   - `forecast(..., use_continuous_quantile_head: Bool = True)`: Automatically rolls out horizons `> 128` in `horizon_length = 128` chunks, appending each chunk's point forecast into the rolling context for the next chunk. When `use_continuous_quantile_head=True`, evaluates `head_quantiles` (`1024 x 10`) on the initial prefill pass and centers its quantile spread (`out_q[c] - out_q[mid]`) onto `result.point(b, h)`.
   - `impute(...)`: Detects contiguous `NaN` gaps and fills them causally using `forecast(...)` (forward-filling leading gaps).

---

## 2. Verification

[`tests/test_timesfm_phase4.mojo`](../../tests/test_timesfm_phase4.mojo) verifies:
- Batched single-chunk (`48 <= 128`) and multi-chunk (`200 > 128`) autoregressive rollout.
- Continuous quantile head (`use_continuous_quantile_head=True` vs `False`).
- Causal `NaN` imputation on both leading and interior gaps.

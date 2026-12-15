# Phase 5: TimesFM 2.5 C-ABI, Python Wrapper & Registry Integration

## 1. Overview

Phase 5 exposes **TimesFM 2.5 (200M)** through `libllamojo.so`, integrates it into the pluggable `LQMRegistry`, and provides a high-level Python wrapper and rolling-origin forecast test suite.

### Deliverables
- **C-ABI Exports** ([`src/llamojo/c_api.mojo`](../../src/llamojo/c_api.mojo)): `llamojo_timesfm_load`, `llamojo_timesfm_free`, `llamojo_timesfm_forecast`, `llamojo_timesfm_forecast_free`, `llamojo_timesfm_forecast_get_data`, `llamojo_timesfm_forecast_n_channels`, `llamojo_timesfm_forecast_point`, `llamojo_timesfm_forecast_quantile`, and `llamojo_timesfm_impute`.
- **LQM Registry**: Registered `"timesfm"` in [`src/llamojo/lqm.mojo`](../../src/llamojo/lqm.mojo) and [`python/llamojo/timesfm.py`](../../python/llamojo/timesfm.py) (`TimesFM(BaseQuantitativeForecaster)`).
- **Tests**: [`tests/test_timesfm_forecast.py`](../../tests/test_timesfm_forecast.py) and [`tests/test_lqm_registry.py`](../../tests/test_lqm_registry.py), wired into [`run-tests.sh`](../../run-tests.sh).

### Usage
```python
from llamojo import load_lqm

with load_lqm("models/timesfm_2.5_200m_q8_0.gguf") as model:
    fc = model.forecast(context, prediction_length=48)
    point = fc.point
    q10, q90 = fc.quantile(0.1), fc.quantile(0.9)
```

---

## 2. Real Checkpoint Verification (`google/timesfm-2.5-200m-pytorch`, `Q8_0`)

- Converted 232 tensors into `models/timesfm_2.5_200m_q8_0.gguf`.
- Rolling-origin backtest (`t_hist=128`, `horizon=48`, trend + 24-step seasonal series):
  - `MAE=0.4507`, `RMSE=0.5563`, `sMAPE=0.0105` (1.05%), `MASE=0.1252`
  - Plot generated at [`build/timesfm_forecast_plot.svg`](../../build/timesfm_forecast_plot.svg).

## 3. Full Regression Suite (`./run-tests.sh`)

- Executed `./run-tests.sh` end-to-end (exit code `0`, `All llamojo tests passed! ✓`):
  - **Mojo suites**: all 33 Mojo test files (including `test_timesfm_phase1..4.mojo` and `test_timestral_*`) passed.
  - **C-ABI suite**: `tests/test_c_abi.c` against `build/libllamojo.so` passed.
  - **Python suites**: `Ran 25 tests in 4.703s` — `OK` (including `tests.test_timesfm_forecast`, `tests.test_timestral_forecast`, `tests.test_lqm_registry`).

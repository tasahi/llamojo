# Phase 5: TimesFM 2.5 C-ABI, Python Wrapper & Registry Integration

## 1. Overview

Phase 5 exposes **TimesFM 2.5 (200M)** through `libllamojo.so`, integrates it into the pluggable `LQMRegistry`, and provides a high-level Python wrapper and rolling-origin forecast test suite.

### Deliverables
- **C-ABI Exports** ([`src/llamojo/c_api.mojo`](../../src/llamojo/c_api.mojo)): `llamojo_timesfm_load`, `llamojo_timesfm_free`, `llamojo_timesfm_forecast`, `llamojo_timesfm_forecast_free`, `llamojo_timesfm_forecast_get_data`, `llamojo_timesfm_forecast_n_channels`, `llamojo_timesfm_forecast_point`, `llamojo_timesfm_forecast_quantile`, and `llamojo_timesfm_impute`.
- **LQM Registry**: Registered `"timesfm"` in [`src/llamojo/lqm.mojo`](../../src/llamojo/lqm.mojo) and [`python/llamojo/timesfm.py`](../../python/llamojo/timesfm.py) (`TimesFM(BaseQuantitativeForecaster)`).
- **Tests**: [`tests/test_timesfm_forecast.py`](../../tests/test_timesfm_forecast.py) and [`tests/test_lqm_registry.py`](../../tests/test_lqm_registry.py), wired into [`run-tests.sh`](../../run-tests.sh).

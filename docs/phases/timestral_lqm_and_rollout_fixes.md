# Timestral LQM Registry, Multi-Patch Rollout, and Verification Fixes

## Overview
This document records the post-Phase 5 improvements and bug fixes for `llamojo`'s Large Quantitative Model (LQM) and Timestral engine:
1. **Autoregressive Multi-Patch Rollout Fix** (`src/llamojo/timestral/forecast.mojo`)
2. **Python Binding & Lifetime Safety Fixes** (`python/llamojo/timestral.py`)
3. **Pluggable LQM Base Interface & Registry** (`src/llamojo/lqm.mojo`, `python/llamojo/lqm.py`)
4. **Zero-Dependency Hugging Face Download & SafeTensors Conversion** (`tools/convert_timestral_to_gguf.py`)
5. **Standard Rolling-Origin Forecast Test, Auto-Download & Plotting** (`tests/test_timestral_forecast.py`)
6. **CI / Test Runner Wiring & Checkpoint Fallback** (`run-tests.sh`, `tests/test_timestral_phase5.mojo`)

---

## 1. Autoregressive Multi-Patch Rollout (`src/llamojo/timestral/forecast.mojo`)

### Root Cause
Timestral's `forecast_query` token predicts one patch (`patch_size = 32` steps) per forward pass. Previously, when `prediction_length > patch_size` (e.g., `horizon = 48`), `TimestralForecaster.forecast_batch` evaluated multiple `forecast_query` horizon patches in a single pass. Because patch 1 (`h = 32..47`) did not condition on patch 0's predicted values (`h = 0..31`), predictions exhibited a sharp discontinuity at `h = 32` (`-5.36` error on a trend + seasonal series).

### Fix
- Extracted the single-pass execution into `_forecast_batch_single_pass(mut self, mut batch: TimeSeriesBatch)`.
- When `t_horizon <= patch_size`, `forecast_batch` delegates directly to `_forecast_batch_single_pass` (bit-for-bit unchanged).
- When `t_horizon > patch_size`, `forecast_batch` rolls out one patch (`step_h = min(ps, t_horizon - offset)`) at a time:
  - Maintains a rolling target buffer initialized with `batch.context_ptr`.
  - Maintains a rolling past-covariate buffer (padded with `NaN` for rolled-out future steps) and slices `batch.known_cov_ptr` to `cur_t_ctx + step_h`.
  - Appends each patch's predicted median (`sub_res.median(b, v, h)`) into the rolling target buffer before predicting the next patch.

### Verified Accuracy Improvement (`Timestral-28M`, `t_hist = 288`, `horizon = 48`)
| Metric | Before (Single-Pass 48) | After (Autoregressive 32+16) |
|---|---|---|
| **MAE** | `1.7871` | `0.3174` |
| **RMSE** | `2.8606` | `0.3813` |
| **sMAPE** | `0.0273` | `0.0047` |
| **MASE** | `0.4964` | `0.0882` |

---

## 2. Python Binding Fixes (`python/llamojo/timestral.py`)
- **`Timestral.close()`**: Added `close(self) -> None` (and routed `__del__` through `self.close()`) so `Timestral` satisfies `BaseQuantitativeForecaster.close` and supports `with load_lqm(...) as model:`.
- **`Forecast.quantiles` lifetime safety**: Returned `arr.reshape(self.shape).copy()` instead of a raw ctypes view so chaining `model.forecast(...).median` never reads freed C memory after the temporary `Forecast` object is garbage-collected.

---

## 3. Pluggable LQM Base Interface & Registry
- **Mojo** ([`src/llamojo/lqm.mojo`](../../src/llamojo/lqm.mojo)): Added `LQMArchitectureInfo`, `list_lqm_architectures()`, and `is_lqm_architecture()`, exported from [`src/llamojo/__init__.mojo`](../../src/llamojo/__init__.mojo).
- **Python** ([`python/llamojo/lqm.py`](../../python/llamojo/lqm.py)): Added `BaseQuantitativeForecaster` (ABC), `LQMRegistry`, `lqm_registry`, and `load_lqm(...)`, exported from [`python/llamojo/__init__.py`](../../python/llamojo/__init__.py). `Timestral` inherits from `BaseQuantitativeForecaster` and auto-registers under `"timestral"`.
- **Unit tests** ([`tests/test_lqm_registry.py`](../../tests/test_lqm_registry.py)): Verifies registration, alias resolution, context-manager lifecycle, and `KeyError` on unknown architectures.

---

## 4. Zero-Dependency HF Download & Conversion (`tools/convert_timestral_to_gguf.py`)
- Added `_download_hf_file(...)`: uses `huggingface_hub.hf_hub_download` if installed, otherwise falls back to `urllib.request` (with optional `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` header).
- Added `_load_safetensors_dict(...)`: uses `safetensors.safe_open` if installed, otherwise falls back to `llamojo.safetensors.SafetensorsFile`.

---

## 5. Standard Forecast Test, Auto-Download & Plotting (`tests/test_timestral_forecast.py`)
- Evaluates rolling-origin forecasting on a trend + seasonal series (`t_hist = 288`, `horizon = 48`, `seasonality = 24`) with harmonic + time `known_covariates`.
- Computes **MAE**, **RMSE**, **sMAPE**, **MASE**, **mean Pinball Loss**, and **80% PICP**, plus determinism and causal `NaN` imputation tests.
- Automatically downloads and converts `mistralai/Timestral-28M` to `models/timestral_28m.gguf` if missing (unless `TIMESTRAL_NO_DOWNLOAD=1`), falling back to `--synthetic` if offline.
- Generates a comparison plot at `build/timestral_forecast_plot.svg` (or PNG via `matplotlib` if `TIMESTRAL_PLOT_PATH=...png` is set).

---

## 6. Test Runner & Checkpoint Fallback (`run-tests.sh`, `tests/test_timestral_phase5.mojo`)
- Wired all 8 `tests/test_timestral_*.mojo` suites, `tests.test_lqm_registry`, and `tests.test_timestral_forecast` into [`run-tests.sh`](../../run-tests.sh).
- Updated [`tests/test_timestral_phase5.mojo`](../../tests/test_timestral_phase5.mojo) to skip `test_numerical_parity_28m` cleanly and fall back to a synthetic GGUF when no real 28M checkpoint is present.

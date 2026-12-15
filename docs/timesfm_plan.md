# TimesFM 2.5 (200M) Implementation Plan in `llamojo`

## 1. Overview & Target Checkpoint

This plan outlines the phased implementation of **Google TimesFM 2.5 (200M)** (`google/timesfm-2.5-200m-pytorch`) as a native Large Quantitative Model (LQM) service in `llamojo`, plugging into the existing [`LQMRegistry`](../python/llamojo/lqm.py) and [`src/llamojo/lqm.mojo`](../src/llamojo/lqm.mojo) architecture.

### Target Model Specifications (`google/timesfm-2.5-200m-pytorch`)
- **Model Type**: `timesfm` (232 tensors in `model.safetensors`, FP32)
- **Context Length**: `16,384`
- **Input Patch Length**: `32` (`tokenizer.*` maps `64 = [32 values, 32 mask]` → `1280`)
- **Output Horizon Length**: `128` (`output_projection_point.*` outputs `1280 = 128 × 10` [point + 9 quantiles])
- **Quantile Horizon Length**: `1024` (`output_projection_quantiles.*` outputs `10240 = 1024 × 10`)
- **Quantiles**: `[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]`
- **Backbone**: `20` decoder-only transformer layers (`hidden_size = 1280`, `num_attention_heads = 16`, `head_dim = 80`, `intermediate_size = 1280`, `rms_norm_eps = 1e-6`)
- **Attention Features**: Causal self-attention with **RoPE**, **QK-Norm** (`query_ln`, `key_ln`), **per-dimension scaling** (`per_dim_scale`), and pre/post RMSNorm (`pre_attn_ln`, `post_attn_ln`, `pre_ff_ln`, `post_ff_ln`).

---

## 2. Component Reuse & Gap Analysis in `llamojo`

| TimesFM 2.5 Component | Status in `llamojo` | Existing File / New Work Needed |
|---|---|---|
| **Pluggable LQM Registry** | **Ready** | Reuse `BaseQuantitativeForecaster`, `LQMRegistry`, `LQMArchitectureInfo` (`python/llamojo/lqm.py`, `src/llamojo/lqm.mojo`) |
| **GGUF & Safetensors I/O** | **Ready** | Reuse `llamojo.gguf`, `SafetensorsFile`, and zero-dependency HF download pattern (`tools/convert_timestral_to_gguf.py`) |
| **Compute Kernels** | **Ready** | Reuse `rms_norm`, QK-Norm, RoPE, `dot_quant_row` (`F32`/`F16`/`Q8_0`), and `parallelize` |
| **Patching & RevIN** | **New** | `src/llamojo/timesfm/patch.mojo`: 32-step patching + binary mask, causal mean/std RevIN (no `asinh`), ResidualBlock tokenizer |
| **Decoder Backbone & Heads** | **New** | `src/llamojo/timesfm/model.mojo`: 20-layer causal decoder + `per_dim_scale` + `output_projection_point` & `output_projection_quantiles` |
| **128-Step Rollout & API** | **New** | `src/llamojo/timesfm/forecast.mojo`: `TimesFMForecaster`, 128-step autoregressive patch rollout, and causal imputation |
| **C-ABI & Python Wrapper** | **New** | `llamojo_timesfm_*` in `src/llamojo/c_api.mojo`, `python/llamojo/timesfm.py` registered as `"timesfm"` |

---

## 3. GGUF Schema & Tensor Mapping

- **Metadata keys**: `general.architecture = "timesfm"`, `timesfm.context_length`, `timesfm.patch_length`, `timesfm.horizon_length`, `timesfm.quantile_horizon_length`, `timesfm.hidden_size`, `timesfm.intermediate_size`, `timesfm.num_hidden_layers`, `timesfm.num_attention_heads`, `timesfm.head_dim`, `timesfm.rms_norm_eps`, `timesfm.quantiles`.
- **Tensor mapping**:
  - `tokenizer.{hidden_layer,output_layer,residual_layer}.{weight,bias}` → `timesfm.tokenizer.*`
  - `stacked_xf.{i}.attn.{qkv_proj.weight,out.weight,query_ln.scale,key_ln.scale,per_dim_scale.per_dim_scale}` → `blk.{i}.attn.*`
  - `stacked_xf.{i}.{pre_attn_ln,post_attn_ln,pre_ff_ln,post_ff_ln}.scale` → `blk.{i}.*`
  - `stacked_xf.{i}.{ff0,ff1}.weight` → `blk.{i}.{ff0,ff1}.weight`
  - `output_projection_point.{hidden_layer,output_layer,residual_layer}.weight` → `timesfm.head_point.*`
  - `output_projection_quantiles.{hidden_layer,output_layer,residual_layer}.weight` → `timesfm.head_quantiles.*`

---

## 4. Phased Implementation Roadmap

### Phase 1: GGUF Schema, Converter & Loader [COMPLETED]
- **Deliverables**:
  - `tools/convert_timesfm_to_gguf.py` supporting `--synthetic`, `--model-id google/timesfm-2.5-200m-pytorch`, `--model-dir`, and `--precision f32|f16|q8_0`.
  - `src/llamojo/timesfm/config.mojo` (`TimesFMConfig`) and `src/llamojo/timesfm/loader.mojo` (`TimesFMModelWeights`, `load_timesfm_weights`).
  - `tests/test_timesfm_phase1.mojo`.
- **Verification**: Synthetic GGUF round-trip and tensor shape/type validation pass.

### Phase 2: Patching, Masking & RevIN [COMPLETED]
- **Deliverables**:
  - `src/llamojo/timesfm/patch.mojo`: Left-padding to multiples of `32`, binary missingness mask `[32 values, 32 mask]`, causal per-patch mean/std RevIN normalization & denormalization, and ResidualBlock tokenizer (`64 → 1280`).
  - `tests/test_timesfm_phase2.mojo`.
- **Verification**: Exact normalization/denormalization round-trip and tokenizer projection parity.

### Phase 3: 20-Layer Decoder Backbone & Output Heads [COMPLETED]
- **Deliverables**:
  - `src/llamojo/timesfm/model.mojo`: `TimesFMState`, causal multi-head attention with QK-Norm, RoPE, and `per_dim_scale`, FFN (`ff0`/`ff1`), `output_projection_point`, and `output_projection_quantiles`.
  - `tests/test_timesfm_phase3.mojo`.
- **Verification**: Single-pass forward execution produces finite point + quantile outputs.

### Phase 4: Forecaster API, 128-Step Rollout & Imputation [COMPLETED]
- **Deliverables**:
  - `src/llamojo/timesfm/forecast.mojo`: `TimesFMForecaster`, `TimesFMForecastResult`, autoregressive 128-step patch rollout for `prediction_length > 128`, and causal `NaN` imputation.
  - `tests/test_timesfm_phase4.mojo`.
- **Verification**: Multi-chunk rollout continuity and `NaN` gap imputation pass.

### Phase 5: C-ABI, Python `TimesFM` Wrapper & Parity Tests [COMPLETED]
- **Deliverables**:
  - Export `llamojo_timesfm_*` C-ABI functions in `src/llamojo/c_api.mojo`.
  - Add `python/llamojo/timesfm.py` (`TimesFM(BaseQuantitativeForecaster)`), register `"timesfm"` in `lqm_registry` and `src/llamojo/lqm.mojo`.
  - Add `tests/test_timesfm_forecast.py` (rolling-origin backtest + metrics + plot) and wire all TimesFM tests into `run-tests.sh`.
- **Verification**: `./run-tests.sh` passes end-to-end and matches PyTorch `google/timesfm-2.5-200m-pytorch` reference outputs.

---

## 5. Post-Phase Gap Remedies
- **Gap 1 — Real `TimesFM-2.5-200M` (`Q8_0`) Conversion & Parity [COMPLETED]**: Converted `google/timesfm-2.5-200m-pytorch` (232 tensors) to `models/timesfm_2.5_200m_q8_0.gguf`, aligned RoPE-before-QK-Norm and `SiLU` FFN activation, and verified `MAE=0.4507`, `RMSE=0.5563`, `sMAPE=0.0105`, `MASE=0.1252`.
- **Gap 2 — 1024-Step Continuous Quantile Head [COMPLETED]**: Wired `head_quantiles` into `TimesFMForecaster.forecast(..., use_continuous_quantile_head=True)` centering quantile spreads onto `result.point(b, h)`.
- **Gap 3 — CPU Multithreading [COMPLETED]**: Added `n_workers = num_performance_cores()` and `max.algorithm.parallelize` in `src/llamojo/timesfm/model.mojo`.
- **Gap 4 — Optional Exogenous Covariate Wrapper [COMPLETED]**: Added XReg standardized ridge residual wrapper in `python/llamojo/timesfm.py` supporting `known_covariates` and `past_covariates`.
- **Gap 5 — Full `./run-tests.sh` Regression Pass [COMPLETED]**: Executed `./run-tests.sh` end-to-end (`All llamojo tests passed! ✓`, 33 Mojo test files, `test_c_abi.c`, and 25 Python unit tests `OK`).

---

## 6. Known Differences vs. Timestral
- **Univariate Backbone**: TimesFM 2.5 is univariate at the transformer level; exogenous covariates can be layered via an optional regression/XReg wrapper in a follow-up phase.
- **CPU Footprint**: At 200M parameters (~800 MB in `F32`), `--precision q8_0` (~215 MB) is recommended for CPU deployment.

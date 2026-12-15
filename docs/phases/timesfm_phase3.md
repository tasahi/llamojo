# Phase 3: TimesFM 2.5 Decoder Backbone & Output Heads

## 1. Overview

Phase 3 implements the 20-layer causal decoder backbone and output projection heads for **TimesFM 2.5 (200M)** in [`src/llamojo/timesfm/model.mojo`](../../src/llamojo/timesfm/model.mojo).

### Key Components
1. **`TimesFMState`**: Pre-allocated scratchpad arena for QKV, attention scores, norms, FFN hidden, and head hidden buffers, with `n_workers` clamped to `num_performance_cores()`.
2. **Causal Attention (`forward_timesfm_attention`)**:
   - Sandwich RMSNorm (`pre_attn_norm`, `post_attn_norm`).
   - Fused QKV projection (`dot_quant_row` supporting `F32`, `F16`, `Q8_0`).
   - Half-split **RoPE** applied **before** per-head **QK-Norm** (`q_norm`, `k_norm`), followed by learned `per_dim_scale` scaling (matching `google-research/timesfm` `transformer.py`).
   - Causal attention (`kp <= qp`).
3. **Feed-Forward Network (`forward_timesfm_ffn`)**:
   - Sandwich RMSNorm (`pre_ff_norm`, `post_ff_norm`), `ff0` + **SiLU (`swish`)**, and `ff1`.
   - Parallelized across `n_workers` via `max.algorithm.parallelize`.
4. **Output Heads (`forward_timesfm_head`, `forward_timesfm`)**:
   - Evaluates `head_point` (`128 x 10`) and `head_quantiles` (`1024 x 10`) on the final patch token and inverts RevIN scaling (`mu + sigma * y`).

---

## 2. Verification

[`tests/test_timesfm_phase3.mojo`](../../tests/test_timesfm_phase3.mojo) verifies end-to-end `forward_timesfm` execution on both `F32` and `Q8_0` synthetic GGUF models.

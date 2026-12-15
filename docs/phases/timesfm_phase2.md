# Phase 2: TimesFM 2.5 Patching, Masking & Causal RevIN

## 1. Overview

Phase 2 implements the input preprocessing and tokenization pipeline for **TimesFM 2.5 (200M)** in [`src/llamojo/timesfm/patch.mojo`](../../src/llamojo/timesfm/patch.mojo).

### Key Components
1. **Causal RevIN (`TimesFMCausalRevINStats`)**:
   - Computes strictly causal per-patch running mean $\mu_p$ and standard deviation $\sigma_p$ via Welford's online algorithm over observed (non-`NaN`, non-`Inf`) points, clamping $\sigma_p \ge 10^{-5}$.
   - `timesfm_revin_normalize`: $(x - \mu_p) / \sigma_p$ for observed points, `0.0` for masked/padded points.
   - `timesfm_revin_denormalize`: $\mu_p + \sigma_p \cdot y$.
2. **Left-Padding & Binary Masking (`TimesFMPatchBuffer`)**:
   - Left-pads `context` to a multiple of `patch_length = 32`.
   - Packs each patch into a 64-dim vector `[32 normalized values, 32 missingness flags]` (`0.0` = observed, `1.0` = missing/padded).
3. **ResidualBlock Tokenizer (`forward_timesfm_tokenizer`)**:
   - Evaluates `output(silu(hidden(x))) + residual(x)` (`64 -> hidden_size`) using `dot_quant_row` (`F32`, `F16`, `Q8_0`).

---

## 2. Verification

[`tests/test_timesfm_phase2.mojo`](../../tests/test_timesfm_phase2.mojo) verifies:
- Exact RevIN normalization/denormalization round-trip and masked zeroing.
- Causal per-patch Welford statistics with left-padding and `NaN` gaps.
- End-to-end `timesfm_patchify_and_embed` on non-multiple-of-32 context (`t_context = 50`).

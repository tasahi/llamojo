---
type: reference
title: "Gemma 4 Audio Support: Phase 3 Implementation Documentation"
description: "Implementation and verification of the pure-Mojo Gemma 4 E2B (gemma4a) USM Conformer audio encoder, 2D Conv subsampling, ClippableLinear matmul, chunked RPE attention, causal depthwise Conv1D, and multimodal projection."
status: completed
tags: [gemma4, gemma4a, conformer, conv2d, rpe-attention, clippable-linear, phase3, mojo]
timestamp: 2026-11-25T00:00:00Z
---

# Gemma 4 Audio Support: Phase 3 Implementation Documentation

## 1. Overview

Phase 3 of the [Gemma 4 E2B Audio Transcription Implementation Plan](./gemma4_audio_transcription_plan.md) implements the complete **USM Conformer Audio Encoder and Multimodal Embedder** in [`src/llamojo/gemma4_audio/conformer.mojo`](../../src/llamojo/gemma4_audio/conformer.mojo) (re-exported via [`src/llamojo/gemma4_audio/__init__.mojo`](../../src/llamojo/gemma4_audio/__init__.mojo) and [`src/llamojo/__init__.mojo`](../../src/llamojo/__init__.mojo)), matching `llama.cpp`'s `clip_graph_gemma4a` (`tools/mtmd/models/gemma4a.cpp`).

---

## 2. Implemented Encoder Architecture (`gemma4_audio_encode`)

1. **`ClippableLinear` Matmul (`gemma4_clippable_matmul`)**:
   - Clamps input activations to `[inp_min, inp_max]` when `clamp.has_inp_clamp` is active, executes `dot_quant_row` across F32/F16/BF16/quantized weights, clamps outputs to `[out_min, out_max]` when `clamp.has_out_clamp` is active, and adds optional `bias` (F32/F16/BF16).
2. **2x Stride-2 Conv2D Subsampling Frontend**:
   - Transposes `[n_mel, n_frames]` input to `[1, n_frames, n_mel]` and runs two `Conv2D(k=3x3, stride=2, pad=1)` passes (`a.conv1d.0.*`, `a.conv1d.1.*`) with channel `LayerNorm(eps=1e-6)` and `ReLU`.
   - Flattens `[C_out, T_out, F_out]` into `[n_pos, F_out * C_out]` with channel innermost (`f * C_out + c`, matching `gemma4a.cpp:36-37`), then projects via `a.input_projection`.
3. **Sinusoidal Relative Positional Encoding (`gemma4_sinusoidal_rpe`)**:
   - Precomputes `[13, n_embd]` encodings for relative distances `[12, 11, ..., 0]` with `num_timescales = n_embd // 2` (`sin` in first half, `cos` in second half).
4. **12-Layer USM Conformer Blocks**:
   - **Macaron FFN 1 (half-step)**: `RMSNorm(ffn_norm)` $\rightarrow$ `ffn_up` $\rightarrow$ `SiLU` $\rightarrow$ `ffn_down` $\rightarrow$ optional `ffn_post_norm`, added with weight `0.5`.
   - **Chunked Local Causal Self-Attention**:
     - Scales $Q$ by $\frac{1}{\sqrt{d_{\text{head}}} \cdot \ln 2} \cdot \text{per\_dim\_scale}$ and $K$ by $\frac{\ln(1+e)}{\ln 2} \cdot \text{per\_dim\_k\_scale}$.
     - Attends each query $g_q$ over causal local window $g_k \in [\max(0, g_q - 11), g_q]$, adding projected relative key scores (`attn_k_rel @ pos_emb[12 - (g_q - g_k)]`), applying attention logit softcapping $50.0 \cdot \tanh(s / 50.0)$, softmax, value aggregation, `attn_out`, and optional `attn_post_norm`.
   - **Causal Depthwise Convolution Module**:
     - Pre-conv `RMSNorm` (`norm_conv_w` from `conv_norm`) $\rightarrow$ `conv_pw1` + GLU (`a * sigmoid(b)`) $\rightarrow$ left-padded (`4` zeros) causal depthwise `Conv1D(k=5)` (`conv_dw`) $\rightarrow$ post-dw `RMSNorm` (`conv_norm_w` from `norm_conv`) $\rightarrow$ `SiLU` $\rightarrow$ `conv_pw2` $\rightarrow$ residual add.
   - **Macaron FFN 2 (half-step)** & **Block Output Norm (`ln2`)**.
5. **Audio Output & Multimodal Embedder**:
   - Projects `[n_pos, 1024] -> [n_pos, 1536]` via `a.pre_encode.out`, applies `RMSNorm(1e-6) * mm.a.soft_emb_norm`, and projects via `mm.a.input_projection` into `Gemma4AudioEmbeddings` (`[n_pos, proj_dim]`).

---

## 3. Public API Surface

Exported from `llamojo.gemma4_audio` and `llamojo`:
- `Gemma4AudioEmbeddings`
- `gemma4_clippable_matmul`
- `gemma4_sinusoidal_rpe`
- `gemma4_audio_encode`

---

## 4. Verification Results

Verified via [`tests/test_gemma4_audio_phase3.mojo`](../../tests/test_gemma4_audio_phase3.mojo) (registered in [`run-tests.sh`](../../run-tests.sh)):
- **`gemma4_clippable_matmul`**: Verified input clamping, output clamping, and post-clamp bias addition (`atol=1e-6`).
- **`gemma4_sinusoidal_rpe`**: Verified `[13, 16]` sinusoidal encodings at `pos=0` (`row 12`) and `pos=12` (`row 0`).
- **End-to-End Conformer & Python Reference Parity**: Executed `gemma4_audio_encode` on a synthetic `gemma4a` `mmproj` GGUF (`n_mel=8, n_frames=17 -> n_pos=5, proj_dim=24`) with active `ClippableLinear` clamps, verifying finite/deterministic `[5, 24]` output and exact numerical parity (`atol=1e-4`) against an independent Python reference implementation of `gemma4a.cpp`.

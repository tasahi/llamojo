---
type: reference
title: "Gemma 4 Audio Support: Phase 2 Implementation Documentation"
description: "Implementation and verification of the pure-Mojo Gemma 4 E2B (gemma4a) mmproj GGUF loader, swapped conv-norm mapping, and ClippableLinear scalar clamp registry."
status: completed
tags: [gemma4, gemma4a, mmproj, gguf, clippable-linear, phase2, mojo]
timestamp: 2026-11-25T00:00:00Z
---

# Gemma 4 Audio Support: Phase 2 Implementation Documentation

## 1. Overview

Phase 2 of the [Gemma 4 E2B Audio Transcription Implementation Plan](./gemma4_audio_transcription_plan.md) implements the pure-Mojo **`mmproj` GGUF loader and `ClippableLinear` clamp registry** in [`src/llamojo/gemma4_audio/mmproj.mojo`](../../src/llamojo/gemma4_audio/mmproj.mojo) (exported via [`src/llamojo/gemma4_audio/__init__.mojo`](../../src/llamojo/gemma4_audio/__init__.mojo) and [`src/llamojo/__init__.mojo`](../../src/llamojo/__init__.mojo)), matching upstream `llama.cpp` (`tools/mtmd/clip.cpp`).

---

## 2. Architecture & Upstream Compatibility Details

### 2.1 Mixed-Modality Projector Resolution & Hardcoded `norm_eps`
- `gemma4_audio_load_mmproj(path, use_mmap=True)` opens the `mmproj` GGUF via [`gguf_load_from_file`](../../src/llamojo/gguf.mojo) and resolves the projector identifier by checking `clip.audio.projector_type` first, then falling back to `clip.projector_type` (matching `clip.cpp:1344-1352`). Any non-`"gemma4a"` projector raises an error.
- Hyperparameters (`n_embd`, `n_ff`, `n_layers`, `n_heads`, `head_dim`, `n_mel_bins`, `proj_dim`) are populated from `clip.audio.*` keys, with `proj_dim` automatically inferred from `mm.a.input_projection.weight` or `a.pre_encode.out.weight` when omitted.
- **`norm_eps = 1e-6f` Override**: Reproducing `clip.cpp:2231-2233`, `Gemma4AudioConfig.norm_eps` is hardcoded to `1e-6f` rather than trusting `clip.audio.attention.layer_norm_epsilon` (early GGUF conversions recorded an incorrect epsilon).

### 2.2 Bound Tensor Inventory & Swapped Conv Norms
`Gemma4AudioMmproj` binds zero-copy pointers (`Gemma4AudioTensor`) across all four pipeline stages:
1. **Conv2D Subsampling Frontend**: `a.conv1d.{0,1}.{weight,bias}`, `a.conv1d.{0,1}.norm.weight`, and `a.input_projection.{weight,bias}`.
2. **12 Conformer Blocks (`Gemma4AudioLayerWeights`, `a.blk.{il}.*`)**:
   - **FFN 1 (half-step)**: `ffn_norm`, `ffn_up`, `ffn_down`, `ffn_post_norm`.
   - **Chunked Self-Attention**: `attn_pre_norm` (with `ln1` fallback), `attn_q`, `attn_k`, `attn_v`, `per_dim_scale`, `per_dim_k_scale`, `attn_k_rel`, `attn_out`, `attn_post_norm`.
   - **Convolution Module (Swapped GGUF Names)**: Upstream `tensor_mapping.py` swapped `conv_norm` and `norm_conv` in GGUF exports (`clip.cpp:3664-3673`). Accordingly:
     - `a.blk.{il}.conv_norm.{weight,bias}` $\rightarrow$ `layer.norm_conv_w/b` (pre-conv RMSNorm)
     - `a.blk.{il}.norm_conv.{weight,bias}` $\rightarrow$ `layer.conv_norm_w/b` (post-depthwise RMSNorm)
     - Pointwise/depthwise weights: `conv_pw1`, `conv_dw`, `conv_pw2`.
   - **FFN 2 (half-step)** & **Output Norm**: `ffn_norm_1`, `ffn_up_1`, `ffn_down_1`, `ffn_post_norm_1`, and `ln2`.
3. **Output & Multimodal Embedder**: `a.pre_encode.out.{weight,bias}`, `mm.a.soft_emb_norm.weight`, and `mm.a.input_projection.weight`.

### 2.3 `ClippableLinear` Scalar Clamp Registry (`Gemma4AudioClampInfo`)
For every `ClippableLinear` `.weight` tensor (`a.input_projection`, `a.pre_encode.out`, `mm.a.input_projection`, and per-layer `ffn_up`, `ffn_down`, `attn_q/k/v/k_rel/out`, `conv_pw1/pw2`, `ffn_up_1/down_1`), the loader strips `.weight` and probes optional scalar tensors:
- `<prefix>.input_min`, `<prefix>.input_max`, `<prefix>.output_min`, `<prefix>.output_max`
- Supports `F32`, `F16` (via `f16_to_f32`), and `BF16` (via `bf16_to_f32`) scalar tensors, defaulting unbound limits to `[-FLT_MAX, +FLT_MAX]`.

---

## 3. Public API Surface

Exported from `llamojo.gemma4_audio` and re-exported at top-level `llamojo`:
- Constants: `GEMMA4_AUDIO_FLT_MAX`, `GEMMA4_AUDIO_NORM_EPS`
- Structs: `Gemma4AudioClampInfo`, `Gemma4AudioTensor`, `Gemma4AudioConfig`, `Gemma4AudioLayerWeights`, `Gemma4AudioMmproj`
- Functions: `gemma4_audio_load_mmproj`

---

## 4. Verification Results

Verified via [`tests/test_gemma4_audio_phase2.mojo`](../../tests/test_gemma4_audio_phase2.mojo) (registered in [`run-tests.sh`](../../run-tests.sh)) using a synthetic spec-compliant `gemma4a` `mmproj` GGUF v3 file:
- **Metadata & `norm_eps` Override**: Confirmed `clip.audio.projector_type == "gemma4a"`, `proj_dim` inference (`24`), and `norm_eps == 1e-6` overriding a `0.05` metadata value.
- **Swapped Conv Norm Verification**: Confirmed distinct sentinel values in `a.blk.{0,1}.conv_norm.weight` (`1.25` / `1.50`) bind to `norm_conv_w` and `a.blk.{0,1}.norm_conv.weight` (`2.75` / `2.50`) bind to `conv_norm_w`.
- **`ClippableLinear` Scalar Parsing**: Confirmed `F32` input/output clamp bounds on `a.input_projection`, `F16` input-only clamp bounds on `a.blk.0.attn_q`, and inactive clamp state on `a.blk.0.ffn_up`.
- **Negative Validation**: Confirmed non-`gemma4a` projector types (e.g. `"gemma4v"`) raise an error cleanly without leaking `GGUFContext` mappings.

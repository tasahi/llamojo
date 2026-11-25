---
type: reference
title: "Gemma 4 Audio Support: Phase 4 Implementation Documentation"
description: "Implementation and verification of multimodal batch.embd injection and pad_token_id=0 PLE lookup in the pure-Mojo Gemma 4 text decoder."
status: completed
tags: [gemma4, gemma4a, multimodal, batch-embd, ple, decoder, phase4, mojo]
timestamp: 2026-11-25T00:00:00Z
---

# Gemma 4 Audio Support: Phase 4 Implementation Documentation

## 1. Overview

Phase 4 of the [Gemma 4 E2B Audio Transcription Implementation Plan](./gemma4_audio_transcription_plan.md) enables [`src/llamojo/backend/gemma4.mojo`](../../src/llamojo/backend/gemma4.mojo) and [`src/llamojo/llama.mojo`](../../src/llamojo/llama.mojo) to ingest pre-projected soft multimodal embeddings (`batch.embd`) produced by Phase 3's Conformer encoder (`gemma4_audio_encode`) alongside standard text tokens (`batch.token`).

---

## 2. Decoder Changes & Upstream Parity

### 2.1 Unscaled `batch.embd` Entry (`forward_gemma4_single_embd`)
- Added optional `input_embd: FloatPtr = null_ptr[Float32]()` to `forward_gemma4_single_token` and added the convenience wrapper `forward_gemma4_single_embd` (re-exported via [`src/llamojo/backend/__init__.mojo`](../../src/llamojo/backend/__init__.mojo) and [`src/llamojo/__init__.mojo`](../../src/llamojo/__init__.mojo)).
- When `Int(input_embd) != 0`, `Step 1` copies `dim` floats directly from `input_embd` into `x` **without** multiplying by $\sqrt{\text{dim}}$, matching `llama.cpp` `src/models/gemma4.cpp:170-171` (text tokens still undergo `dequantize_row` + $\sqrt{\text{dim}}$ scaling).

### 2.2 `pad_token_id = 0` PLE Lookup
- In `Step 2` (Dual-Stream Per-Layer Embeddings), when `is_embd_input` is true, `per_layer_token_embd` is indexed with `ple_token = 0` (`pad_token_id = 0`) instead of `token`, scaled by $\sqrt{\text{ple\_dim}}$, and fused with the context projection `RMSNorm((x @ per_layer_model_proj) / sqrt(dim))` via `(proj + tok_embd) / sqrt(2.0)`—matching `llama.cpp` `src/models/gemma4.cpp:493-504`.

### 2.3 Mixed Prefill Dispatch in `llama_decode`
- Updated the `cfg.arch == "gemma4"` branch in [`src/llamojo/llama.mojo`](../../src/llamojo/llama.mojo#L628-L698) to inspect `Int(batch.embd) != 0`:
  - `has_embd == True`: calls `forward_gemma4_single_embd(batch.embd.unsafe_offset(tok_idx * dim), pos, ...)` without dereferencing `batch.token`.
  - `has_embd == False`: preserves the exact existing `forward_gemma4_single_token` execution path.

---

## 3. Verification Results

Verified via [`tests/test_gemma4_audio_phase4.mojo`](../../tests/test_gemma4_audio_phase4.mojo) (registered in [`run-tests.sh`](../../run-tests.sh)):
- **Token-0 vs. Scaled `batch.embd` Parity**: Verified bit-exact agreement (`atol=1e-5`) between `forward_gemma4_single_token(token=0)` and `forward_gemma4_single_embd(token_embd[0] * sqrt(dim))`.
- **PLE `pad_token_id = 0` Verification**: Verified `forward_gemma4_single_embd` diverges from `forward_gemma4_single_token(token=3)` when `token_embd[3] == token_embd[0]` but `per_layer_token_embd[3] != per_layer_token_embd[0]`.
- **Unscaled Input Verification**: Verified `forward_gemma4_single_embd` does not apply an extra $\sqrt{\text{dim}}$ scaling factor.
- **Mixed Text + Soft-Embedding `llama_decode` Prefill**: Loaded a synthetic `gemma4` GGUF (`n_layers=1, dim=256, ple_dim=32, vocab=16`), executed sequential `llama_decode` calls (`text[2] -> embd[3] -> text[1]` across `pos=0..5`), and confirmed `ctx[].n_tokens == 6` with finite softcapped logits in `[-30.0, 30.0]`.

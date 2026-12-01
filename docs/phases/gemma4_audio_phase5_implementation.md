---
type: reference
title: "Gemma 4 Audio Support: Phase 5 Implementation Documentation"
description: "Implementation and verification of the end-to-end Gemma 4 E2B audio transcription pipeline, C-ABI exports, and Python Gemma4AudioTranscriber wrapper."
status: completed
tags: [gemma4, gemma4a, transcribe, c-abi, python, phase5, mojo]
timestamp: 2026-11-25T00:00:00Z
---

# Gemma 4 Audio Support: Phase 5 Implementation Documentation

## 1. Overview

Phase 5 of the [Gemma 4 E2B Audio Transcription Implementation Plan](./gemma4_audio_transcription_plan.md) connects the Phase 1–4 components into an end-to-end pure-Mojo transcription pipeline ([`src/llamojo/gemma4_audio/transcribe.mojo`](../../src/llamojo/gemma4_audio/transcribe.mojo)), exposes C-ABI symbols in [`src/llamojo/c_api.mojo`](../../src/llamojo/c_api.mojo), and provides a Python `Gemma4AudioTranscriber` wrapper in [`python/llamojo/gemma4_audio.py`](../../python/llamojo/gemma4_audio.py).

---

## 2. End-to-End Pipeline & API Surface

### 2.1 Mojo Orchestration (`transcribe.mojo`)
- **`Gemma4AudioContext` & `gemma4_audio_init_from_file`**: Loads the Gemma 4 decoder GGUF (`llama_model_load_from_file`), initializes `llama_context` and `llama_vocab`, loads the companion `gemma4a` `mmproj` GGUF (`gemma4_audio_load_mmproj`), and precomputes `Gemma4AudioFrontendCache`.
- **`gemma4_audio_encode_pcm`**: Runs `gemma4_audio_preprocess` + `gemma4_audio_encode`, concatenating soft audio embeddings across 30 s chunks when audio exceeds 30 s.
- **`gemma4_audio_transcribe_chunk`**:
  1. Encodes the chunk's `Gemma4AudioMel` into `[n_pos, proj_dim]` embeddings and verifies `proj_dim == hidden_dim`.
  2. Clears KV cache (`llama_kv_cache_clear`) and builds Gemma 4 turn tokens (`<bos>`, `<start_of_turn>user\n`, `<boa>` `256000`) + `<eoa>` `258883` + ASR instruction prompt (`gemma4_audio_default_prompt`) + `<end_of_turn>\n<start_of_turn>model\n`.
  3. Runs sequential `llama_decode` prefill across prefix tokens (`batch.token`), soft audio embeddings (`batch.embd`), and suffix prompt tokens (`batch.token`).
  4. Runs greedy autoregressive decoding until `EOS` (`1`, `106`, or model EOG).
- **`gemma4_audio_transcribe_pcm` & `gemma4_audio_transcribe_wav`**: Splits long audio into 30 s chunks and concatenates decoded chunk transcripts.

### 2.2 C-ABI Exports (`src/llamojo/c_api.mojo`) & Python Bindings
- Exported `@export` C-ABI symbols:
  - `gemma4_audio_init_from_file(model_path, mmproj_path, n_ctx, n_threads)`
  - `gemma4_audio_free(ctx)`
  - `gemma4_audio_encode_wav(ctx, wav_path, out_embd, max_floats)`
  - `gemma4_audio_transcribe_wav(ctx, wav_path, prompt, language, max_tokens, out_buf, out_buf_size)`
- Registered `argtypes`/`restype` in [`python/llamojo/_lib.py`](../../python/llamojo/_lib.py) and exposed [`Gemma4AudioTranscriber`](../../python/llamojo/gemma4_audio.py) in [`python/llamojo/__init__.py`](../../python/llamojo/__init__.py).

---

## 3. Verification Results

Verified via [`tests/test_gemma4_audio_phase5.mojo`](../../tests/test_gemma4_audio_phase5.mojo) (registered in [`run-tests.sh`](../../run-tests.sh)) and Python import checks under the `moj` conda environment:
- **Prompt Formatting**: Verified generic and language-specialized `gemma4_audio_default_prompt` outputs.
- **1 s & 31 s Multi-Chunk Encoding + Transcription**: Loaded matched synthetic `gemma4` text (`dim=256, n_layers=1, ffn=6144, vocab=16`) and `gemma4a` `mmproj` (`n_mel=128, n_embd=16, proj_dim=256`) GGUFs; verified `[25, 256]` encoding on 1 s PCM, single-chunk mixed prefill + greedy decode, and 2-chunk 31 s PCM (`496,000` samples) transcription with clean KV cache reset between chunks.
- **Python Import**: Verified `from llamojo import Gemma4AudioTranscriber` loads cleanly.

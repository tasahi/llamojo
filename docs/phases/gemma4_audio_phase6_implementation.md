---
type: reference
title: "Gemma 4 Audio Support: Phase 6 Implementation Documentation"
description: "Implementation and benchmark verification of the multi-threaded Gemma 4 E2B (gemma4a) Conformer encoder, zero-allocation Gemma4AudioEncoderArena, and standalone benchmark CLI."
status: completed
tags: [gemma4, gemma4a, conformer, arena, parallelize, benchmark, phase6, mojo]
timestamp: 2026-11-29T00:00:00Z
---

# Gemma 4 Audio Support: Phase 6 Implementation Documentation

## 1. Overview

Phase 6 of the [Gemma 4 E2B Audio Transcription Implementation Plan](./gemma4_audio_transcription_plan.md) upgrades the pure-Mojo USM Conformer encoder ([`src/llamojo/gemma4_audio/conformer.mojo`](../../src/llamojo/gemma4_audio/conformer.mojo)) with a reusable zero-steady-state-allocation scratch arena and multi-threaded compute kernels, integrates arena reuse into `Gemma4AudioContext` ([`src/llamojo/gemma4_audio/transcribe.mojo`](../../src/llamojo/gemma4_audio/transcribe.mojo)), and adds a standalone performance benchmark CLI ([`tools/bench_gemma4_audio.mojo`](../../tools/bench_gemma4_audio.mojo)).

---

## 2. Zero-Allocation Encoder Arena (`Gemma4AudioEncoderArena`)

- **Single-Growth Reusable Capacity**: `Gemma4AudioEncoderArena.ensure_capacity(mm, n_mel, n_frames, n_pos, n_workers)` allocates or grows internal scratch buffers (`sscp_in`, `sscp_c0`, `sscp_c1`, `sscp_flat`, `conv_w_buf`, `conv_b_buf`, `conv_norm_buf`, `norm_w_buf`, `dw_w_buf`, `dw_b_buf`, `cur`, `cur_proj`, `tmp_norm`, `tmp_out`, `tmp_ff`, `tmp_pw1`, `tmp_glu`, `tmp_dw`, `q_buf`, `k_buf`, `v_buf`, `rpe_k_buf`, `pos_emb`, `q_dim_scale`, `k_dim_scale`, `x_clamped_scratch`, `attn_scores`, `attn_probs`) strictly when needed, tracking allocations via `alloc_count`.
- **Cached Sinusoidal RPE**: `[13, n_embd]` relative positional encodings (`gemma4_sinusoidal_rpe`) are precomputed inside `arena.pos_emb` once per embedding dimension (`rpe_n_embd`).
- **Context Integration & Backward Compatibility**:
  - `gemma4_audio_encode_with_arena` is exported in [`src/llamojo/gemma4_audio/__init__.mojo`](../../src/llamojo/gemma4_audio/__init__.mojo) and [`src/llamojo/__init__.mojo`](../../src/llamojo/__init__.mojo).
  - `Gemma4AudioContext` owns an `encoder_arena` reused across all 30 s chunks in `gemma4_audio_encode_pcm` and `gemma4_audio_transcribe_chunk`, freed cleanly in `Gemma4AudioContext.free()`.
  - `gemma4_audio_encode` remains available as a convenience wrapper creating and freeing a temporary arena.

---

## 3. Multi-Threaded Kernel Breakdown (`max.algorithm.parallelize`)

When `n_threads > 1` (or `num_performance_cores() > 1` with `n_threads == 0`), work is sharded across disjoint output slices using per-worker scratch segments (`x_clamped_scratch` strided by `max_in_dim`, `attn_scores`/`attn_probs` strided by `16`):

1. **Subsampling Frontend**:
   - `_conv2d_stride2_pad1_relu_norm_mt`: Parallelizes `Conv2D(3x3, stride=2, pad=1)` over output channels `oc`, then channel `LayerNorm(eps=1e-6) + ReLU` across spatial locations `(oy, ox)`.
   - Input spectrogram transpose (`[n_mel, n_frames] -> [n_frames, n_mel]`) and Conv2D flatten (`[c1, h2, w2] -> [n_pos, w2 * c1]`) run in parallel across frames/tokens.
2. **`ClippableLinear` Sequence Matmul (`_clippable_matmul_seq_mt`)**:
   - Parallelizes across sequence positions `t` (`0..n_seq`) using `dot_quant_row` and per-worker input clamping scratch, while preserving the 5-argument `gemma4_clippable_matmul` API.
3. **Conformer Layers**:
   - `_rms_norm_seq_mt`, `_silu_inplace_mt`, `_add_scaled_residual_mt`, GLU gating, causal depthwise `Conv1D` (`dw_worker`), Q/K per-dim scaling (`scale_worker`), and chunked causal local RPE self-attention (`attn_worker` over query positions `gq` with window `k_len <= 12` and `50.0 * tanh(score / 50.0)` softcapping) all execute in parallel without heap allocations.

---

## 4. Benchmark CLI (`tools/bench_gemma4_audio.mojo`)

Supports both real `mmproj`/`.wav` inputs and self-contained synthetic benchmarks:

```bash
mojo -I src -I vendor/llama2.mojo -I vendor/MojoLlama/src tools/bench_gemma4_audio.mojo \
    [--mmproj path.gguf] [--wav audio.wav] [--seconds 5] [--iters 2] [--threads 0]
```

Measured results (in the `moj` environment inside this 1-performance-core container):
- **Phase 6 Test (`2 s` audio -> `50` tokens, `n_mel=128, n_embd=64, n_ff=128, n_layers=2, n_heads=4, proj_dim=64`)**:
  - `1T`: `3.52 ms` (`RTF = 0.00176`)
  - `4T`: `54.13 ms` (`RTF = 0.02707`) — expected dispatch overhead on tiny `50x64` matrices relative to compute
  - Arena reuse across `2s -> 1s -> 2s`: `alloc_count = 1`, exact output parity (`atol = 1e-6`)
- **Benchmark CLI (`5 s` audio -> `125` tokens, `n_mel=128, n_embd=128, n_ff=256, n_layers=4, n_heads=4, proj_dim=128`, `iters=2`)**:
  - DSP Frontend (`4T`): `4.51–8.22 ms` (`499` frames, `RTF = 0.00090–0.00164`)
  - Conformer (`1T`): `43.61 ms` (`RTF = 0.00872`, `2,866.3 tokens/s`, `arena.alloc_count = 1`)
  - Conformer (`4T`): `37.91 ms` (`RTF = 0.00758`, `3,297.6 tokens/s`, `arena.alloc_count = 1`)

---

## 5. Verification Summary

All 6 Gemma 4 Audio test suites (registered in [`run-tests.sh`](../../run-tests.sh)) and the benchmark CLI passed under `source /home/tasahi/miniconda/bin/activate moj`:
- [`tests/test_gemma4_audio_phase1.mojo`](../../tests/test_gemma4_audio_phase1.mojo): Passed (`exit code 0`).
- [`tests/test_gemma4_audio_phase2.mojo`](../../tests/test_gemma4_audio_phase2.mojo): Passed (`exit code 0`).
- [`tests/test_gemma4_audio_phase3.mojo`](../../tests/test_gemma4_audio_phase3.mojo): Passed (`exit code 0`; Python reference parity `sample[0,0]=-1.7384788`, `sample[4,23]=-1.7643808`).
- [`tests/test_gemma4_audio_phase4.mojo`](../../tests/test_gemma4_audio_phase4.mojo): Passed (`exit code 0`, using `models/llamojo_p4_gemma4.gguf`).
- [`tests/test_gemma4_audio_phase5.mojo`](../../tests/test_gemma4_audio_phase5.mojo): Passed (`exit code 0`).
- [`tests/test_gemma4_audio_phase6.mojo`](../../tests/test_gemma4_audio_phase6.mojo): Passed (`exit code 0`; `1T vs 4T max_diff=0.0`, `alloc_count=1`).
- [`tools/bench_gemma4_audio.mojo`](../../tools/bench_gemma4_audio.mojo): Executed cleanly (`1T` and `--threads 4`, `arena.alloc_count = 1`).

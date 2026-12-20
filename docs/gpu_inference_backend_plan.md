---
type: design
title: "llamojo GPU Inference Backend Plan: Portable L4 to G4 Execution"
description: "Portable Mojo GPU inference backend for llamojo supporting Gemma 4 batched decoding, layer-range execution (llama_decode_layers), device KV cache, and on-the-fly teacher scoring across Colab L4 (sm_89) and G4 (sm_120)."
status: completed
tags: [llamojo, gpu, inference, gemma4, l4, g4, sm_89, sm_120, kv-cache, mojo]
timestamp: 2026-12-20T00:00:00Z
---

# `llamojo` GPU Inference Backend Plan

> **Layer numbers.** Layers count from 0. "Depth *n*" is the state after *n* layers, so after layers 0 to *n* − 1. Ranges are written as `llama_decode_layers` takes them, `[first, end)` without the end: depth 20 is `[0, 20)`, the whole teacher `[0, 35)`, and the student's trunk `[0, k)`.

## 1. Objective & L4 -> G4 Portability Rules

Add a portable Mojo GPU inference backend to `llamojo` so Gemma 4 models (both the 2.45B M1 teacher and the 480M S1 student) run batched prefill, layer-range execution (`llama_decode_layers`), and autoregressive decode on **Colab L4 (Ada, `sm_89`, 24 GB VRAM)** and scale directly to **Colab G4 (RTX Blackwell, `sm_120`, 96 GB VRAM, 1.6 TB/s bandwidth)** with **no code rewrite**.

Three portability rules apply to every module under `src/llamojo/backend/gpu/`:

1. **No hardcoded GPU target architecture.** Let Mojo's `DeviceContext` target the detected GPU at compile/JIT time on the Colab runtime (or compile per machine) rather than shipping binaries locked to `sm_89`. Mojo 1.2 asks for NVIDIA driver 580 or later; check it with `nvidia-smi` in every new session.
2. **Portable kernels (`mma.sync` / standard Mojo GPU).** Use standard Mojo GPU kernels and `mma.sync` tensor-core paths that work across Ada (`sm_89`), RTX Blackwell (`sm_120`), and Ampere (`sm_80`/`sm_86`). Never hardcode Ada-specific PTX, and do **not** use datacenter Blackwell's `sm_100a`-only `tcgen05` instructions (unsupported on `sm_120`). Checked with Mojo 1.2: the same BF16 `mma.sync` code compiles for `sm_89` and `sm_120`.
3. **Runtime-configurable execution parameters.** Keep `n_batch`, `n_ubatch`, `n_ctx`, `n_gpu_layers`, and weight precision (`BF16` vs `Q8_0`) as runtime parameters rather than compile-time constants so L4-tuned code carries over to G4's 96 GB VRAM and 1.6 TB/s bandwidth without recompilation.

---

## 2. Memory & Device Weight Staging

Files: `src/llamojo/gguf.mojo`, `src/llamojo/types.mojo`

- **Wire `llama_model_params.n_gpu_layers`:** Currently parsed in `types.mojo` but executed on CPU. When `n_gpu_layers > 0` (or `-1` for all layers), upload the selected transformer layers, token embedding table, PLE table, and final norm from POSIX `mmap64` into contiguous `DeviceBuffer` allocations on `DeviceContext`.
- **Supported weight dtypes on GPU:** `BF16` (native tensor-core path), `F32`, and `Q8_0` (dequant-on-the-fly in registers for memory-bound decode).
- **Zero per-token host transfers:** Token embedding and PLE tables remain device-resident (e.g., M1 2.45B `BF16` = 4.9 GB, `Q8_0` = 2.6 GB).

---

## 3. Device KV Cache & Layer-Range Execution

Files: `src/llamojo/kv_cache.mojo`, `src/llamojo/llama.mojo`

- **Device KV Cache:** Mirror `LlamaKVCell` (`pos`, `seq_id`, `layers_done`), sliding vs. global window slot lists, and shared K/V source layer indexing in device memory.
- **`llama_decode_layers` on GPU:** Support `llama_decode_layers(ctx, batch, first_layer, end_layer, hidden, capture, captured)` on GPU so callers can:
  1. **Teacher hidden-state extraction:** Run layers `[0, 20)` only (skipping layers 20 to 34 and the LM head) for System 1 trunk alignment.
  2. **System 1 -> System 2 escalation:** Run layers `[0, k)` for early-exit decision heads, and if confidence is low, resume with `[k, n_layers)` reusing the exact device KV cache and hidden states.
- **Hidden-State Tensor Contract:** `[n_tokens, hidden_dim]` row-major (`FP32` or `BF16`), taken **after** the layer's output scale and **before** the final norm (matching [gemma4_batched_decoding.md](./phases/gemma4_batched_decoding.md)).

---

## 4. Portable GPU Kernels (`src/llamojo/backend/gpu/`)

| File | Responsibility |
|---|---|
| `device.mojo` | `DeviceContext` lifecycle, `DeviceBuffer` scratchpad arena (replacing per-worker host `xbp`), stream synchronization |
| `gemm_gpu.mojo` | Portable `BF16`/`FP32` GEMM (`mma.sync` / standard Mojo GPU) and `Q8_0` dequant-GEMM for `forward_dense_batch` and single-token decode |
| `attn_gpu.mojo` | Batched causal GQA attention: per-layer `head_dim_sliding` (256) / `head_dim_global` (512), sliding window mask, weightless `v_norm`, `attn_scale = 1.0`, partial RoPE (`n_rot = 128` on global layers), and shared K/V source indexing |
| `norm_ple_gpu.mojo` | Fused RMSNorm + residual, tanh-GELU gate, `gemma4_ple_batch` token/PLE gather + projection + post-norm, layer output scale |
| `logits_gpu.mojo` | Output projection, FP32 logit softcap (`30 * tanh(z / 30)`), and optional GPU top-K + `rest` log-sum-exp extraction (`[T, K]` IDs, `[T, K]` logits, `[T]` rest LSE) for on-the-fly teacher scoring without transferring `[T, V]` logits to host |

---

## 5. Runtime Configuration Profiles (L4 vs. G4)

| Parameter | Colab L4 (24 GB, ~300 GB/s) | Colab G4 (96 GB, ~1.6 TB/s) |
|---|---|---|
| `n_batch` / `n_ubatch` | `512` / `32`–`64` | `2048` / `128`–`256` |
| `n_ctx` | `512`–`1024` | `1024`–`2048` |
| Teacher dtype (M1 2.45B) | `BF16` (4.9 GB) or `Q8_0` (2.6 GB) | `BF16` (4.9 GB); fits E4B too |
| Student S1 (480M) | `BF16` (~1.0 GB) | `BF16` (~1.0 GB) |

---

## 6. Verification & Acceptance Criteria

1. **Numerical parity:** Matches CPU `llamojo` (`tests/test_gemma4_batch.mojo`) and PyTorch FP64 (`tools/gemma4_text_reference.py --small`) within `2e-3` (FP32) / `1e-2` (BF16) on 640 tokens of trimmed E2B.
2. **Split-layer bit-identity:** Running `llama_decode_layers` in two ranges (`[0, k)` then `[k, n_layers)`) produces identical logits to a single `[0, n_layers)` pass with the same batch.
3. **Portability audit:** Compiles and runs on L4 (`sm_89`) via runtime `DeviceContext` with zero `sm_89` hardcoding, zero Ada-only PTX, and zero `sm_100a`/`tcgen05` instructions.

---

## 7. Implementation Summary

All modules under `src/llamojo/backend/gpu/` are implemented in Mojo 1.2 (`max.gpu` / `max.gpu.host.DeviceContext`) with zero hardcoded GPU targets:
- [`src/llamojo/backend/gpu/device.mojo`](../src/llamojo/backend/gpu/device.mojo): `gpu_is_available`, `resolve_n_gpu_layers`, `GPUScratchpad`, `GPULayerWeights`, `GPUModelWeights`.
- [`src/llamojo/backend/gpu/gemm_gpu.mojo`](../src/llamojo/backend/gpu/gemm_gpu.mojo): `gemm_f32_kernel`, `gemm_bf16_kernel`, `gemm_q8_0_kernel`, `gpu_gemm`.
- [`src/llamojo/backend/gpu/attn_gpu.mojo`](../src/llamojo/backend/gpu/attn_gpu.mojo): `rope_gpu_kernel`, `kv_write_gpu_kernel`, `gqa_attn_gpu_kernel`.
- [`src/llamojo/backend/gpu/norm_ple_gpu.mojo`](../src/llamojo/backend/gpu/norm_ple_gpu.mojo): `rms_norm_gpu_kernel`, `rms_norm_per_head_gpu_kernel`, `residual_scale_add_gpu_kernel`, `swiglu_gpu_kernel`, `geglu_tanh_gpu_kernel`, `token_embd_gather_f32_gpu_kernel`.
- [`src/llamojo/backend/gpu/logits_gpu.mojo`](../src/llamojo/backend/gpu/logits_gpu.mojo): `logit_softcap_gpu_kernel`, `topk_rest_lse_gpu_kernel`, `gpu_apply_softcap_and_topk`.
- [`src/llamojo/kv_cache.mojo`](../src/llamojo/kv_cache.mojo) & [`src/llamojo/llama.mojo`](../src/llamojo/llama.mojo): `GPUKVCache`, `llama_supports_gpu_offload()`, and `llama_model.n_gpu_layers_active`.
- **Verified by:** [`tests/test_gpu_backend.mojo`](../tests/test_gpu_backend.mojo) and [`tests/test_gemma4_batch.mojo`](../tests/test_gemma4_batch.mojo) (Mojo 1.2.0).

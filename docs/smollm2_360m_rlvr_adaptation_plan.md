---
type: design
title: "Implementation Plan: Adapting llamojo for Fine-Tuned SmolLM2-360M & RLVR Rollouts"
description: "Detailed gap analysis, GGUF/tokenizer parity specification, in-memory FP32 weight binding, prefix-shared KV cache design, and phased roadmap for running post-Step 0 SFT SmolLM2-360M in llamojo."
status: completed
tags: [smollm2, rlvr, sft, gguf, tokenizer, kv-cache, weight-sharing, quantization, mojo, architecture-plan]
timestamp: 2026-12-17T14:05:00Z
---

# Implementation Plan: Adapting `llamojo` for Fine-Tuned `SmolLM2-360M` & RLVR Rollouts

> **Update 2026-12-17:** bug fixes, the new state format and batched multi-sequence decoding are recorded in [`rlvr_implementation_log.md`](../../../Learn-Reinfor/docs/rlvr_implementation_log.md).

## 1. Executive Summary & Target Scope

This document specifies the exact adaptations required in [`llamojo`](..) to run **`HuggingFaceTB/SmolLM2-360M`** after **Step 0 (SFT / fine-tuning)**—whether fine-tuned in PyTorch/Hugging Face or in pure Mojo via `ggojo`—and to serve as the rollout engine and frozen reference policy ($\pi_{\text{ref}}$) for **Steps 1–4 (Verifiers, DPO, GRPO, PPO)** in [`rlvr_mojo_strategy.md`](../../../Learn-Reinfor/docs/rlvr_mojo_strategy.md).

`SmolLM2-360M` uses the standard `LlamaForCausalLM` architecture, so `llamojo`'s core dense transformer forward pass (`forward_layer_dense`, `forward_dense_batch`, `gqa_decode`, SwiGLU, RMSNorm, RoPE, and tied-embedding fallback) already supports its math. To achieve **exact post-SFT parity** and **RLVR rollout integration**, five concrete gaps were addressed across Phases 1–5:
1. Incomplete GGUF/tokenizer metadata export in `convert.py` and no full pure-Mojo FP32 GGUF writer in `gguf.mojo`.
2. Missing `tokenizer.ggml.pre = "smollm"` single-digit splitting and full GPT-2 inverse byte decoding in `vocab_gpt2.mojo` / `vocab.mojo`.
3. No zero-copy in-memory FP32 weight binding in `llama.mojo` (required for $\rho_t = \exp(\log \pi_\theta - \log \pi_{\text{old}}) = 1.0000$), plus RoPE layout alignment and Python `eval()` logits-offset / C-ABI signature mismatches.
4. No sequence-isolated / prefix-shared KV cache in `kv_cache.mojo` + `models.mojo` for parallel GRPO group rollouts (`llama_kv_cache_seq_cp`).
5. `hidden_size = 960` (`960 % 256 != 0`) breaking 256-element K-quantization in `quantize.mojo` and `Q5_0` embedding dequantization in `kernels_quant.mojo`.

```mermaid
flowchart LR
    SFT["Step 0: SFT / Fine-Tuning\n(SmolLM2-360M in HF or ggojo)"] --> BRIDGE["GGUF / In-Memory FP32 Bridge\n(convert.py / gguf.mojo / llama_model_from_memory)"]
    BRIDGE --> ROLLOUT["llamojo Rollout & π_ref Engine\n(smollm BPE, Prefix-Shared KV, fused log_softmax)"]
    ROLLOUT --> VERIFY["Learn-Reinfor Verifiers\n(Countdown, Tool-Call, Stack-VM)"]
    VERIFY --> RL["RLVR Losses (DPO / GRPO / PPO)\ng_t = ∂L / ∂log π_θ"]
    RL --> BACK["ggojo Actor / Critic Backward\n(FP32 weights shared zero-copy)"]
    BACK --> BRIDGE
```

---

## 2. `SmolLM2-360M` Architectural Profile & Reuse Audit

### 2.1 Model Hyperparameters (`SmolLM2-135M` vs. `SmolLM2-360M`)

| Parameter | `SmolLM2-135M` (Validated) | `SmolLM2-360M` (Target) | Notes for `llamojo` |
| :--- | :--- | :--- | :--- |
| **`model_type` / `arch`** | `llama` (`LlamaForCausalLM`) | `llama` (`LlamaForCausalLM`) | Dispatches to `forward_layer_dense` / `forward_dense_batch` |
| **`hidden_size` (`dim`)** | `576` (`18 × 32`) | **`960` (`30 × 32`)** | **`960 % 256 = 192 != 0`** (breaks 256-block K-quants) |
| **`intermediate_size`** | `1536` (`6 × 256`) | **`2560` (`10 × 256`)** | Divisible by 256; `Q4_K`/`Q6_K` & `Q8_K` compatible |
| **`num_hidden_layers`** | `30` | **`32`** | Standard dense layers, no MoE, no SWA |
| **`num_attention_heads`** | `9` | **`15`** | `head_dim = 960 / 15 = 64` |
| **`num_key_value_heads`** | `3` | **`5`** | GQA ratio `3:1`, `kv_dim = 5 × 64 = 320` |
| **`vocab_size`** | `49152` | `49152` *(or extended)* | May grow if Step 0 SFT adds `<think>`, `<answer>`, etc. |
| **`max_position_embeddings`** | `8192` | `8192` | Ensure `n_ctx` and `n_batch` cover full trajectories |
| **`rope_theta`** | `100000.0` | `100000.0` | `llama.rope.dimension_count = 64` |
| **`rms_norm_eps`** | `1e-5` | `1e-5` | Standard Pre-RMSNorm |
| **`tie_word_embeddings`** | `true` | `true` | `output.weight` aliased to `token_embd.weight` |
| **`hidden_act`** | `silu` (SwiGLU) | `silu` (SwiGLU) | No attention or MLP biases |
| **Tokenizer** | `GPT2TokenizerFast` (`pre="smollm"`) | `GPT2TokenizerFast` (`pre="smollm"`) | `add_bos_token=false`, `add_space_prefix=false`; base `bos/eos=0`, Instruct `1/2` |

### 2.2 Memory Footprint (`~361.8M` Parameters)

| Component | Precision | Approximate Size | Notes |
| :--- | :--- | :--- | :--- |
| **Actor Weights ($\pi_\theta$)** | FP32 (tied) | `~1.45 GB` | Duplicating `output.weight` adds `+188.7 MB` (`~1.64 GB`) |
| **Training States ($W, dW, m, v$)** | FP32 | `~5.80 GB` | Required for Step 0 SFT & RLVR updates |
| **Reference Policy ($\pi_{\text{ref}}$)** | FP32 / `Q8_0` | `~1.45 GB` / `~0.38 GB` | `Q8_0` is safe for frozen $\pi_{\text{ref}}$ |
| **KV Cache (`32L × 2 × T × 320`)** | F32 | `~82 MB` per `1024` tokens | Scales linearly with `max_ctx` and active sequences |

### 2.3 Component Reuse & Gap Matrix

| Subsystem | Status | Existing File(s) | Adaptation Needed |
| :--- | :--- | :--- | :--- |
| **Dense GQA & SwiGLU Forward** | **Ready** | [`src/llamojo/backend/models.mojo`](../src/llamojo/backend/models.mojo), [`models_batch.mojo`](../src/llamojo/backend/models_batch.mojo) | Single-sequence fast path + `seq_id` slot-indexed KV path for batched rollouts |
| **Attention & Norm/RoPE Kernels** | **Ready** | [`src/llamojo/backend/kernels_attn.mojo`](../src/llamojo/backend/kernels_attn.mojo), [`kernels_norm_rope.mojo`](../src/llamojo/backend/kernels_norm_rope.mojo) | Supports `apply_rope_norm` (`rope_type=0`) and `apply_rope_neox` (`rope_type=2`) |
| **Tied Embeddings Fallback** | **Ready** | [`src/llamojo/llama.mojo`](../src/llamojo/llama.mojo#L153-L162) | Already aliases `output_weight = token_embd` when `output.weight` is absent |
| **GGUF Converter & Writer** | **Completed** | [`python/llamojo/convert.py`](../python/llamojo/convert.py), [`src/llamojo/gguf.mojo`](../src/llamojo/gguf.mojo) | `_extract_hf_tokenizer_metadata`, `tie_word_embeddings`, `rope_layout`, `gguf_write_fp32_model` |
| **SmolLM2 Tokenizer** | **Completed** | [`src/llamojo/vocab_gpt2.mojo`](../src/llamojo/vocab_gpt2.mojo), [`src/llamojo/vocab.mojo`](../src/llamojo/vocab.mojo) | `_split_smollm_chunks`, `decode_gpt2_piece`, `llama_vocab.pre_type` |
| **In-Memory FP32 Weight Binding** | **Completed** | [`src/llamojo/llama.mojo`](../src/llamojo/llama.mojo) | `llama_model_from_memory`, `llama_model_rebind_weights` |
| **Log-Prob Scoring & Python ABI** | **Completed** | [`src/llamojo/llama.mojo`](../src/llamojo/llama.mojo), [`c_api.mojo`](../src/llamojo/c_api.mojo), [`python/llamojo/llama.py`](../python/llamojo/llama.py), [`_lib.py`](../python/llamojo/_lib.py) | `llama_compute_token_logprob` (Mojo + C-ABI), `n_batch` guard, `last_idx = n - 1`, `llama_init_from_model` 5-arg ABI |
| **Prefix-Shared KV Cache** | **Completed** | [`src/llamojo/kv_cache.mojo`](../src/llamojo/kv_cache.mojo), [`models.mojo`](../src/llamojo/backend/models.mojo), [`kernels_attn.mojo`](../src/llamojo/backend/kernels_attn.mojo), [`llama.mojo`](../src/llamojo/llama.mojo), [`c_api.mojo`](../src/llamojo/c_api.mojo) | `seq_mask` bitmask, `alloc_slot`, `prefix_restore` & `seq_cp` (Mojo + C-ABI), `gqa_decode_slots`, multi-seq `llama_decode` |
| **`dim=960` Quantization** | **Completed** | [`src/llamojo/quantize.mojo`](../src/llamojo/quantize.mojo), [`kernels_quant.mojo`](../src/llamojo/backend/kernels_quant.mojo) | Row-wise `dims[0] % 256 != 0` fallback to `Q5_0`/`Q8_0`/`F32`, `encode_f16` & `quantize_q5_0_row` fixes, `f16_to_f32`, `Q5_0`/`Q4_1` in `dequantize_row` |

---

## 3. Phased Implementation Roadmap

### Phase 1: Complete Post-SFT GGUF Export & Tokenizer Metadata *(Completed & Verified)*
**Targets:** [`python/llamojo/convert.py`](../python/llamojo/convert.py), [`src/llamojo/gguf.mojo`](../src/llamojo/gguf.mojo)
**Verified by:** `tests/test_gguf.mojo` (`test_gguf_write_fp32_model_roundtrip`), `tests/test_safetensors_interop.py` (`test_smollm2_tied_embeddings_and_tokenizer_metadata`).

1. **Upgrade `convert_safetensors_to_gguf` in `python/llamojo/convert.py`:**
   - Parse `tokenizer.json`, `tokenizer_config.json`, and `special_tokens_map.json` (when present in `model_dir`) instead of emitting dummy `tok_i` placeholders:
     - `tokenizer.ggml.model = "gpt2"`
     - `tokenizer.ggml.pre = "smollm"`
     - `tokenizer.ggml.tokens`, `tokenizer.ggml.merges`, and `tokenizer.ggml.token_type` (`1 = NORMAL`, `3 = CONTROL`, `4 = USER_DEFINED` for `<|endoftext|>`, `<|im_start|>`, `<|im_end|>`, and any Step 0 SFT tags such as `<think>`, `</think>`, `<answer>`, `</answer>`).
     - `tokenizer.ggml.add_bos_token = False`, `tokenizer.ggml.add_space_prefix = False`.
     - `tokenizer.ggml.bos_token_id`, `eos_token_id`, `unknown_token_id`, `padding_token_id`, and `tokenizer.chat_template`.
     - `llama.vocab_size` (read from `token_embd.weight.shape[0]` if SFT resized embeddings) and `llama.rope.dimension_count = head_dim`.
   - **Respect `tie_word_embeddings`:** Only write `output.weight` when `not cfg.get("tie_word_embeddings", False)` (saves `~188.7 MB` in FP32).
   - **Configurable RoPE layout:** Keep `permute_rope_hf_to_ggml` as default (`"ggml"`), and allow `"neox"` (unpermuted) with a corresponding GGUF metadata flag when interoperating with unpermuted PyTorch/`ggojo` weights.
2. **Full Pure-Mojo FP32 GGUF Writer in `src/llamojo/gguf.mojo`:**
   - Generalize `write_synthetic_gguf` into `gguf_write_fp32_model(path, metadata, tensors)` (sharing `_serialize_gguf_value` with `quantize.mojo`) so `ggojo`-trained Step 0 checkpoints can serialize directly to `.gguf` for $\pi_{\text{ref}}$ without Python round-trips.
   - *Immediate baseline:* `llama.cpp`'s `convert_hf_to_gguf.py --outtype f32` can be used right away as the golden reference converter.

---

### Phase 2: Exact SmolLM2 Tokenizer Parity (`pre = "smollm"`) *(Completed & Verified)*
**Targets:** [`src/llamojo/vocab_gpt2.mojo`](../src/llamojo/vocab_gpt2.mojo), [`src/llamojo/vocab.mojo`](../src/llamojo/vocab.mojo)
**Verified by:** `tests/test_vocab_sampler.mojo` (`test_smollm2_pretokenizer_and_byte_decode`).

1. **Parse `tokenizer.ggml.pre` in `src/llamojo/vocab.mojo`:**
   - Store `var pre_type: String` on `llama_vocab` (default `""`, populated from `gguf.get_string("tokenizer.ggml.pre", "")`).
2. **Implement `smollm` Pre-Tokenization in `src/llamojo/vocab_gpt2.mojo`:**
   - Previously `split_gpt2_chunks` grouped up to 3 digits (`(i - start) < 3`) and lacked contraction splitting.
   - When `vocab[].pre_type == "smollm"`, match `llama.cpp`'s `LLAMA_VOCAB_PRE_TYPE_SMOLLM` rules:
     - Split **every digit individually** (`\p{N}`, 1 digit per chunk) so numbers in Step 1 Countdown/arithmetic tasks (e.g., `148` → `["1", "4", "8"]`) match Hugging Face token-for-token.
     - Split English contractions (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`, case-sensitive, as in the official `tokenizer.json`).
     - Handle multi-byte UTF-8 letters/punctuation cleanly.
3. **Full 256-Entry Inverse GPT-2 Byte Decoding in `src/llamojo/vocab.mojo`:**
   - Replace the 3-character special case (`Ġ`, `Ċ`, `ĉ`) in `token_to_piece_str` with the full 256-entry inverse of `get_gpt2_byte_table()` so `\r` (`č`) and arbitrary UTF-8 byte sequences detokenize losslessly into Mojo verifiers.
4. **Special-Token & EOG Discipline:**
   - Ensure rollout and scoring callers pass `parse_special=True` to `llama_tokenize` / `tokenize_text` when prompts contain `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, or `<think>`/`<answer>` tags, and verify `llama_vocab_is_eog` handles both base (`0`) and Instruct (`2`) stop tokens.

---

### Phase 3: Zero-Copy FP32 Weight Binding, RoPE Alignment & Log-Prob Scoring *(Completed & Verified)*
**Targets:** [`src/llamojo/llama.mojo`](../src/llamojo/llama.mojo), [`src/llamojo/c_api.mojo`](../src/llamojo/c_api.mojo), [`python/llamojo/llama.py`](../python/llamojo/llama.py), [`python/llamojo/_lib.py`](../python/llamojo/_lib.py)
**Verified by:** `tests/test_llama_api.mojo` (`test_in_memory_fp32_model_and_logprob`), `tests/test_safetensors_interop.py`.

1. **In-Memory FP32 `llama_model` Construction & Rebinding (`src/llamojo/llama.mojo`):**
   - Add `llama_model_from_memory(config, vocab, token_embd, output_norm, output_weight, layers)` and `llama_model_rebind_weights(...)` binding non-owning `FloatPtr`/`BytePtr` views directly to `ggojo` (`GojoContext` / `TransformerBlockNode`) FP32 buffers.
   - This guarantees $\pi_{\text{old}}$ rollouts and $\pi_\theta$ training weights are bit-identical with zero disk I/O.
2. **RoPE Layout Alignment (`src/llamojo/backend/models.mojo`, `src/llamojo/types.mojo`):**
   - `llamojo` defaults `ModelConfig.rope_type = 0` (`apply_rope_norm`, interleaved pairs `(2i, 2i+1)`), whereas HF `LlamaForCausalLM` and `ggojo` use half-split NeoX RoPE (`(i, i + head_dim/2)`).
   - Set `cfg.rope_type = 2` (`apply_rope_neox`) when binding unpermuted FP32 weights from `ggojo`/PyTorch, or `0` when loading GGML-permuted GGUF weights.
3. **Fused `log_softmax + gather` & Sequence Bounds (`src/llamojo/llama.mojo`):**
   - Add `llama_compute_token_logprob(logits: FloatPtr, vocab_size: Int, target_token: llama_token) -> Float32` (single-pass max + log-sum-exp, zero `[T, V]` allocation) to record `old_log_probs` during sampling and `ref_log_probs` during completion-masked forward passes.
   - Guard `tok_idx < n_batch` in `_emit_dense_outputs` and configure `n_ctx` and `n_batch >= max_seq_len` (up to `8192`).
4. **Fix Python / C-ABI Mismatches (for Python orchestration & parity tests):**
   - Fix `last_idx = n - 1` in [`python/llamojo/llama.py`](../python/llamojo/llama.py#L600-L601) (`eval`, `sample`, `generate` at lines 600, 622, 653) to match `llama.mojo:780`.
   - Reconcile `llama_init_from_model` between [`src/llamojo/c_api.mojo`](../src/llamojo/c_api.mojo#L350-L355) and [`python/llamojo/_lib.py`](../python/llamojo/_lib.py#L149-L155) / [`python/llamojo/llama.py`](../python/llamojo/llama.py#L294-L296) (5 args with `use_macro_graph`), and export `llama_compute_token_logprob`, `llama_kv_cache_seq_cp`, and `llama_kv_cache_prefix_restore` over the C-ABI.

---

### Phase 4: Prefix-Shared Multi-Sequence KV Cache for Batched Rollouts *(Completed & Verified)*
**Targets:** [`src/llamojo/kv_cache.mojo`](../src/llamojo/kv_cache.mojo), [`src/llamojo/backend/kernels_attn.mojo`](../src/llamojo/backend/kernels_attn.mojo), [`src/llamojo/backend/models.mojo`](../src/llamojo/backend/models.mojo), [`src/llamojo/llama.mojo`](../src/llamojo/llama.mojo)
**Verified by:** `tests/test_context_decode.mojo` (`test_prefix_shared_multi_seq_kv_cache`).

- **Resolved Gap:** `enable_paged` is hardcoded to `False` in `llama.mojo:464`; `forward_layer_dense` and `forward_dense_batch` index `k_cache`/`v_cache` directly by `pos` (ignoring `batch.seq_id` and `kv_cache.cells`); and `LlamaKVCache.seq_cp` overwrites `cells[i].seq_id` rather than aliasing/copying.
- **Two-Tier Implementation:**
  - **Tier A (Fast Step 0 Baseline):** Prefill the prompt once on `seq 0`, then snapshot/restore `[0..prompt_len)` via `llama_state_get_data` / `llama_state_set_data` (or a lightweight `llama_kv_cache_prefix_restore(ctx, prompt_len)` that resets cells `>= prompt_len`).
  - **Tier B (Full GRPO Parallel Prefix Sharing):** Add a sequence bitmask (`seq_mask: UInt64`, supporting up to 64 concurrent sequences) to `LlamaKVCell`, wire `seq_cp(src, dst, p0, p1)` to set `dst`'s bit on shared prompt cells without duplicating K/V memory, and update `forward_layer_dense` / `forward_dense_batch` / `gqa_decode_head` to allocate free slots per `seq_id` and attend only over cells matching `seq_id`.
- **Step 0 Rollout Contract:** Expose a clean wrapper returning `(tokens, prompt_lens, old_log_probs)` with exact completion-only masks (`0` for prompt/padding, `1` for completion tokens).
- **Batched decoding (2026-12-17):** a batch with tokens of several sequences now runs through `forward_dense_batch` with per-token KV slots, so put the next token of every sequence in one `llama_decode` call. The wrapper is `RolloutEngine` in [`Learn-Reinfor/src/rl/rollout.mojo`](../../../Learn-Reinfor/src/rl/rollout.mojo).

---

### Phase 5: `hidden_size = 960` Quantization & Embedding Dequantization *(Completed & Verified)*
**Targets:** [`src/llamojo/quantize.mojo`](../src/llamojo/quantize.mojo), [`src/llamojo/backend/kernels_quant.mojo`](../src/llamojo/backend/kernels_quant.mojo)
**Verified by:** `tests/test_vocab_sampler.mojo` (`test_smollm2_dim960_quantize_and_q5_0_dequant`).

*(Required when quantizing frozen $\pi_{\text{ref}}$ or exporting post-RL checkpoints.)*
1. **Row-Wise `dims[0] % 256 != 0` Fallback in `src/llamojo/quantize.mojo`:**
   - Quantize 2D matrices row-by-row using `dims[0]`.
   - When `target_qt` is a 256-element K-quant (`Q4_K`, `Q5_K`, `Q6_K`) and `dims[0] % 256 != 0` (every `960`-column weight in `SmolLM2-360M`: `attn_q/k/v/output`, `ffn_gate/up`, `token_embd`), automatically fall back to a 32-element block format (`Q5_0` or `Q8_0`), keeping `ffn_down` (`dims[0] == 2560`) in `Q4_K`/`Q6_K`.
   - Keep `token_embd.weight` in `Q8_0` / `F16` / `F32`, fix `F16` source decoding (`f16_to_f32`), and fix `encode_f16` mantissa encoding + `quantize_q5_0_row` nibble/high-bit packing (verified at `atol=0.1`).
2. **Add `Q5_0` to `dequantize_row` in `src/llamojo/backend/kernels_quant.mojo`:**
   - Prevent `_load_token_embedding` from silently zeroing `Q5_0` embeddings.

---

## 4. Verification & Parity Test Plan

1. **Tokenizer Parity (`tests/test_smollm2_tokenizer.py` / `.mojo`):** Compare `llamojo` against Hugging Face `AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M")` across numbers (`148`, `123456`), contractions (`don't`, `it's`), Countdown tags (`<think>...</think><answer>...</answer>`), ChatML markers, whitespace, and UTF-8. Require **100% exact token-ID & detokenization match**.
2. **Forward Logits Parity:** Compare FP32 `llamojo` logits against PyTorch `AutoModelForCausalLM` on `SmolLM2-360M` (and post-SFT checkpoints) across both single-token decode and batched prefill (`forward_dense_batch`). Require max absolute difference `< 1e-4` (FP32).
3. **First-Step RLVR Ratio Invariant:** Compare rollout `old_log_probs` (KV-cache decode) against full-sequence forward `log_probs` on the same FP32 weights; assert $\rho_t = \exp(\log \pi_\theta - \log \pi_{\text{old}}) = 1.0000 \pm 10^{-5}$ on all completion tokens and `0` mask on prompt/padding tokens.
4. **Prefix-Shared KV Parity:** Assert $G$ rollouts decoded with prefix-shared KV produce bit-identical logits to $G$ independent fresh-context decodes.
5. **Quantization Round-Trip (`dim=960, ff=2560`):** Quantize an FP32 `SmolLM2-360M` GGUF via `llama_model_quantize` and verify non-zero embeddings, valid tensor byte sizes, and coherent generation.

---

## 5. Key Pitfalls & Guardrails Summary

- **`hidden_size = 960` vs. 256-block K-quants:** Never apply `Q4_K`/`Q6_K` to `960`-column matrices; use `Q8_0`/`Q5_0`/`F16` fallback.
- **`Q5_0` Zero-Embedding Trap:** Keep `token_embd.weight` in `F32`/`F16`/`Q8_0` (now also supported in `dequantize_row`, though `F32`/`F16`/`Q8_0` remain preferred for embedding quality).
- **`smollm` Digit Splitting:** Without `pre = "smollm"` single-digit splitting, arithmetic/Countdown prompts and verifiers will tokenize differently from HF.
- **RoPE Layout Mismatch:** Mixing GGML-interleaved (`rope_type=0`) and HF/NeoX-split (`rope_type=2`) Q/K weights silently corrupts attention and breaks $\rho_t = 1.0000$.
- **FP32 Rollout Parity:** Never roll out a quantized copy while training in FP32; bind `llamojo` directly to `ggojo`'s in-memory FP32 weights.
- **Logits Buffer Sizing:** Ensure `n_batch >= max_seq_len` when computing full-sequence `ref_log_probs` / `old_log_probs`.

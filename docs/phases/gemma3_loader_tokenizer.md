---
title: "Gemma 3: GGUF Loader, Tokenizer and Forward Pass"
type: "reference"
status: "Completed"
date: "2026-12-18"
---

# Gemma 3: GGUF loader, tokenizer and forward pass

llamojo loads `gemma3` GGUF files, tokenizes exactly as Hugging Face does, and decodes in the
batched paths: single-sequence prefill and the multi-sequence path used by Learn-Reinfor rollouts.
This is the inference side of training Gemma 3 270M on multilingual Countdown. Training (ggojo) is
not covered here.

Test model: `gemma-3-270m-it` as `data/gemma-3-270m-it-Q8_0.gguf` (ggml-org, converted by llama.cpp)
and `data/gemma-3-270m-it-F16.gguf` (unsloth). Neither is gated on Hugging Face. Use is subject to the
Gemma terms.

## Gemma 3 270M as stored in the GGUF

| | Value | Where it comes from |
|---|---|---|
| Layers, width, FFN | 18, 640, 2048 | `gemma3.block_count`, `embedding_length`, `feed_forward_length` |
| Heads | 4 query heads, 1 KV head, head size 256 (Q is 640 → 1024) | `attention.head_count[_kv]`, `attention.key_length` |
| Vocabulary | 262,144, embeddings tied to the output | `tokenizer.ggml.tokens`; no `output.weight` |
| Attention | 5 sliding-window layers (window 512) for each global layer: global at 5, 11 and 17 | `attention.sliding_window`; the 6-layer period is llama.cpp's rule, since the file stores no pattern |
| RoPE base | 1e6 on global layers, 1e4 on sliding layers | `rope.freq_base`; the sliding-layer base is a llama.cpp constant |
| Query scale | 1/√256 | Not stored; llama.cpp derives it as 1/√head_size (27B: 1/√(width/heads)) |
| Embedding scale | √640 | Gemma convention |
| Norms | attention and FFN norms before and after each block, plus Q/K norms | `post_attention_norm`, `post_ffw_norm`, `attn_q_norm`, `attn_k_norm` |
| Norm weights | **Stored as HF weight + 1.** The forward pass uses a plain RMSNorm and must not add 1 again | Checked against the HF safetensors: GGUF = HF + 1 exactly for layer 0 `attn_q_norm` and `attn_norm`, and for `output_norm` |
| End tokens | EOS is `<eos>` (1); replies end with `<end_of_turn>` (106), which the file does not name | `tokenizer.ggml.eos_token_id`; HF `eos_token_id` is 106 |

## Loader

- `ModelConfig` has three new fields:
  - `query_scale`: 0 means 1/√head_size;
  - `embd_scale`: 1 for other architectures;
  - `swa_period`.

  `GGUFContext.build_model_config` fills them for `gemma3`, together with `rope_theta_swa`,
  `head_dim_swa` and `logit_softcap` (0, since Gemma 3 has no softcap).
- `gemma3_apply_layer_plan` (in `llama.mojo`) runs after loading:
  - It fills the per-layer plan in `LayerWeights.g4_*`, the fields the Gemma 4 path already uses:
    sliding or global, the RoPE base, heads, head size and FFN size. Each layer writes its own KV.
  - A per-layer `gemma3.attention.sliding_window_pattern` array overrides the 6-layer rule if a file
    has one.
  - It checks the shape of every tensor against the metadata.
  - It rejects expert blocks, a value length different from the key length, and RoPE scaling. Gemma 3
    4B and larger scale only the global layers, which is not implemented.

  The tensors themselves were already bound by name for every architecture.

## Tokenizer

Hugging Face's Gemma 3 tokenizer:
1. replaces each space with `▁`, with no prefix and no pre-splitting;
2. runs BPE over the whole span;
3. falls back to bytes for unknown characters;
4. always cuts its 6,415 added tokens out of the raw text first.

The GGUF stores it as a SentencePiece vocabulary with scores (−(id − 494)), with
`add_space_prefix = false`, and with the added tokens typed as CONTROL (`<start_of_turn>`,
`<unusedN>`, …) or USER_DEFINED:
- newline and tab runs;
- space runs, stored with real spaces;
- HTML tags such as `<table>`;
- image markers.

Changes in `vocab.mojo`:
- `gemma3` joins the architectures without a space prefix.
- `eot_id` is set to `<end_of_turn>` when the file names none, so `llama_vocab_is_eog` stops on it.
- **USER_DEFINED pieces are always cut out of the raw text** (`split_user_defined`, set for
  `gemma3`), as llama.cpp and Hugging Face do. CONTROL pieces still need `parse_special`.
  - Without this, `"a  b"` gives `a ▁ ▁b`-style splits instead of the two-space token 138.
  - `"\n\n"` and HTML tags also tokenize differently.
- The piece matching is now one helper, `_encode_with_pieces`. It finds the leftmost-longest match and
  buckets the candidates by first byte, because Gemma 3 has about 6,400 of them. Other vocabularies
  behave as before.
- Detokenizing turns every `▁` in a piece into a space, not only a leading one, as llama.cpp and the
  HF decoder do. Gemma 3 has merged pieces such as `>▁</`. GPT-2-style vocabularies are unchanged.

The BPE merging is the existing SentencePiece score path (`tokenize_spm`).

## Tests

`tests/test_gemma3.mojo` (in `run-tests.sh`) skips with a message when the GGUF is missing.
- **Loader:**
  - every config value and the per-layer plan (global at 5, 11 and 17);
  - every tensor bound, with the weight types;
  - the F16 file too;
  - a Llama-shaped file labelled `gemma3` fails to load.
- **Tokenizer:**
  - 318 cases in `tests/fixtures/gemma3_tokenizer_cases.tsv`, written by
    `tools/gen_gemma3_tokenizer_cases.py` from the HF `tokenizer.json` (`tokenizers` 0.23).
  - The cases include:
    - English and Spanish Countdown prompts;
    - the chat template with special tokens;
    - whitespace and newline runs, tabs and HTML;
    - accents, CJK, emoji and byte fallback;
    - every README line.
  - Plain text is checked with and without `parse_special`.
  - Each case compares the token ids, and compares the detokenized text with HF
    `decode(ids, skip_special_tokens=False)`.
  - All 318 match.
  - A local run on 15,102 more lines (all docs, a Spanish transcript, source code) also matched
    exactly. That corpus is not committed.
- **Mutation checks** (each was caught):
  - no USER_DEFINED splitting;
  - converting only a leading `▁`;
  - the wrong sliding-layer rule `l % 6`.
- **Other models:** SmolLM2's token ids and detokenized text are identical before and after the
  change on chat-template, Spanish, whitespace and code samples. The local TinyLlama files are empty,
  so no other SentencePiece model was compared.

## Forward pass

Gemma 3 runs in `forward_dense_batch` (`backend/models_batch.mojo`) behind `cfg.arch == "gemma3"`,
with the same matrix-matrix layout and KV cache as the Llama models.

| Step | Gemma 3 |
|---|---|
| Embedding | Token embeddings × √640 (`cfg.embd_scale`), in `_load_token_embedding`. Embeddings passed in `batch.embd` are not scaled, as in llama.cpp |
| Q and K | RMSNorm per head (`attn_q_norm`, `attn_k_norm`), then NeoX RoPE with the layer's base (`g4_rope_theta`). `rope_type` is set to NeoX for `gemma3` |
| Attention | Scale `cfg.query_scale` (1/16). Sliding layers keep the keys in (pos − 512, pos]; global layers keep all |
| Attention output | `attn_output`, then RMSNorm (`post_attention_norm`), then the residual add |
| FFN | `ffn_norm`, gate and up, tanh-GELU(gate) × up, down, RMSNorm (`post_ffw_norm`), then the residual add |
| Output | Final RMSNorm and the tied LM head; no logit softcap |

The KV cache is laid out in one of two ways:
- **Position-indexed (single sequence):** the window is applied per layer inside `gqa_decode_head`.
- **Slot-indexed (multi-sequence):** `_decode_multi_seq_batched` collects two slot lists per token,
  all of the sequence's keys for the global layers and the windowed ones for the sliding layers.
  `forward_dense_batch` takes the second list through `attn_slots_swa` / `n_attn_slots_swa`.
  `_collect_attn_slots` has a `window` argument for this.

`llama_decode` sends every Gemma 3 batch, including single tokens, through these batched paths, never
the per-token `forward_layer_dense`.

**Checks** (`test_forward` and `test_generate` in `tests/test_gemma3.mojo`):
- **Reference:** `tools/gemma3_reference_logits.py` is an independent float64 NumPy forward pass
  written from the HF `Gemma3ForCausalLM` computation, reading the F16 GGUF weights. Its greedy
  answers are "The capital of France is Paris." and "La capital de España es Madrid."
  `tests/fixtures/gemma3_reference_logits.tsv` stores its top-20 and 64 fixed logits at 25 positions:
  - every position of the chat prompt;
  - positions 0 to 599 of a 600-token text (0, 1, 100, 300, 511, 512, 513, 540, 599), past the window.
- **Error:** with the F16 model, the largest logit error is **1.3e-4** in both the single-sequence
  and the multi-sequence path (tolerance 2e-3), and the argmax agrees everywhere.
- **Batch independence:** multi-sequence decoding one token per batch gives bit-identical logits to
  32-token interleaved batches.
- **Generation:** greedy decoding with the Q8_0 model answers "Paris" and "Madrid" and stops at
  `<end_of_turn>`.
- **Mutations** (each caught):
  - no sliding window (error 6.1, argmax unchanged, so logits must be compared and not only argmax);
  - the multi-sequence path ignoring the sliding-window list (only that path fails);
  - one RoPE base for all layers;
  - SiLU instead of GELU;
  - no post-norms.

**Speed** (i7-1255U, 2 workers), for a 150-token prompt copied to 32 sequences, then 32 tokens per step
with logits:

| Model | Prefill, 150 tokens | Decode step, 32 sequences |
|---|---:|---:|
| Gemma 3 270M Q8_0 | 0.83 s | 0.42 s |
| Gemma 3 270M F16 | 0.85 s | 0.41 s |
| SmolLM2 135M Q4_K_M | 1.41 s | 0.30 s |

Rollouts should therefore take about 1.4× as long per token as with SmolLM2. The LM head over 262,144
tokens dominates each decode step. The prefill is faster because Gemma 3 has 18 layers to SmolLM2's 30.

**Not done:**
- Linear RoPE scaling of the global layers (4B and larger; the loader rejects it).
- Training: the ggojo block and the ggojo→llamojo bridge for the new tensors.
- Countdown prompts are about 350 tokens, under the window, so in Learn-Reinfor the sliding layers
  see the same keys as the global ones.

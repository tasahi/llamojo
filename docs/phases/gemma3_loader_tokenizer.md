---
title: "Gemma 3: GGUF Loader and Tokenizer"
type: "reference"
status: "Completed (loader and tokenizer; forward pass not implemented)"
date: "2026-12-18"
---

# Gemma 3: GGUF loader and tokenizer

This step lets llamojo load `gemma3` GGUF files and tokenize exactly as Hugging Face does. It is the
first step toward training Gemma 3 270M on multilingual Countdown in Learn-Reinfor. **The forward
pass is not implemented yet:** `llama_decode` returns -1 for a `gemma3` model, so it never runs the
Llama path and returns wrong logits.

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
- `llama_decode` refuses `gemma3` until the forward pass exists.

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
  - `llama_decode` returns -1;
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

## Next: the forward pass

Not done here:
- embedding × √640;
- Q/K RMSNorm per head;
- post-attention and post-FFN norms;
- the GELU-tanh gate;
- per-layer RoPE base and sliding window;
- query scale 1/16.

It should go into the batched multi-sequence path (`_decode_multi_seq_batched`), which Learn-Reinfor's
rollouts and reference scorer use, not into the single-token Gemma 4 path. Countdown sequences are
about 350 tokens, under the 512 window, so the sliding window never cuts anything there.

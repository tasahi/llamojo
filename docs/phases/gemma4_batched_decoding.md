---
title: "Gemma 4: Batched Decoding, Several Sequences and Layer Ranges"
type: "reference"
status: "Completed"
date: "2026-12-19"
---

# Gemma 4: batched decoding, several sequences and layer ranges

Gemma 4 text models used to run one token and one sequence at a time. They now go through `forward_dense_batch`, like
Llama and Gemma 3: up to 32 tokens pass through each layer together, and the tokens may belong to different
sequences.

## What changed

- **`llama_decode`** needs no new arguments. Sequence IDs now work for Gemma 4; before, they were ignored.
  `llama_kv_cache_seq_cp` shares a prefix between sequences.
- **`llama_decode_layers`** is new. It runs only some of the layers, for every model in the batched path:

  ```mojo
  # hidden[n_tokens, dim]: the output of layer k - 1, then of the last layer
  llama_decode_layers(ctx, batch, 0, k, hidden)
  llama_decode_layers(ctx, batch, k, n_layers, hidden)      # continues, and computes the logits
  # captured[2, n_tokens, dim]: the outputs of layers 4 and 9
  llama_decode_layers(ctx, batch, 0, n_layers, capture=[4, 9], captured=taps)
  ```

  It returns -1 when the cache lacks layers that the call needs: the token itself, or an earlier one of its
  sequence, has not been through them. A cache in that state cannot be saved (`llama_state_get_data` returns 0).
- Models without some of the Gemma 4 weights (used in tests) still take the one-token path.

## Gemma 4 in the batched path

| Part | How |
|---|---|
| Layer shapes | Heads, head size and FFN width per layer; cache rows are as wide as the widest layer |
| Shared K/V | Sharing layers compute only Q and read the cache of their source layer |
| Values | RMS norm without weights, per head |
| RoPE | Global layers rotate only the first dimensions of each head |
| Attention window | Sliding layers and global layers get separate lists of cache slots |
| Per-layer embeddings | Computed once per group of tokens, for the layers that run |

Slots are attended in order of position, so a result does not depend on which slots a sequence happened to get.

## Implementation

| Where | What |
|---|---|
| `llama.mojo`: `_decode` | Checks behind `llama_decode` and `llama_decode_layers`; chooses the batched or the one-token path |
| `llama.mojo`: `_decode_batched` | Splits the batch into groups of up to 32, assigns cache slots, lists the slots each token attends |
| `llama.mojo`: `LayerRun` | The layer range, and where hidden states are read and written |
| `backend/models_batch.mojo`: `gemma4_ple_batch` | Per-layer embeddings of one group |
| `backend/models_batch.mojo`: `forward_dense_batch` | The layers, shared with Llama and Gemma 3 |
| `kv_cache.mojo`: `layers_done` | Per slot, how many layers have written their K/V |

**One group of tokens.** The weights are read once per group instead of once per token, which is where the speed
comes from. Every key of the group is in the cache before any query attends, and each token attends only positions up
to its own, so the result is the same as decoding one token after another. If a position is decoded twice and an
earlier token of the group attends the old entry, the group ends there and a new one starts.

**Position or slot.** With only sequence 0, the cache is indexed by position. The first use of another sequence
switches the context to slots, until the cache is cleared.

**Stopping and continuing.** `layers_done` is set to `end_layer` when a token stops early. Before a call, nothing is
changed until `_layer_run_possible` has found that:

- the batch's own tokens have been through every layer before `first_layer`;
- all earlier tokens of their sequences have been through every layer before `end_layer`.

So after a decision at layer *k*, send **all** tokens of the sequence that have stopped at *k* through the remaining
layers, not only the last one. The per-layer embeddings depend on the token, not on the hidden state: a call that
starts at a later layer computes them again from the batch, which must hold the same tokens.

**Hidden states** are taken after the layer's output scale and before the final norm. `hidden` has one row per token in
batch order, and `captured` one such block per entry of `capture`.

## Limits

- `llama_decode_layers` returns -1 for mixture-of-experts models, which are not in the batched path.
- Gemma 4 12B and 31B are still rejected by the loader (`attention_k_eq_v` is not implemented).

## Checks

`tests/test_gemma4_batch.mojo` uses two small random models from `tools/gemma4_text_reference.py --small`:

- logits and every layer output against Hugging Face, for several batch sizes and 1 or 2 threads;
- the same hidden states as the one-token path, for tokens and for embeddings in the batch;
- forked sequences and every split into two layer ranges: bit-identical;
- calls that the cache cannot support are refused.

On Gemma 4 E2B with a trimmed vocabulary (640 tokens, BF16), the logits differ from the one-token path by at most 0.0009.

| E2B, 2 workers, machine busy with other work | One token at a time (before) | Batched |
|---|---:|---:|
| Prefill, Q8_0 | 0.39 tokens/s | 8.2 |
| Prefill, BF16 | 0.22 tokens/s | 6.3 |

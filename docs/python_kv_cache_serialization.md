---
type: reference
title: "Python KV Cache & Context State Serialization (save_state & load_state)"
description: "Architecture for serializing, saving, and restoring execution context, sequence tokens, and KV cache buffers to disk."
status: completed
tags: [kv-cache, state-serialization, save-state, load-state, context-preservation]
timestamp: 2026-11-05T00:00:00Z
---

# Python KV Cache & Context State Serialization (`save_state` & `load_state`)

## 1. Overview

This document describes the implementation of context state and KV-cache serialization in `llamojo`'s Python bindings, closing the parity gap with `llama-cpp-python`'s `save_state()` and `load_state()`.

This capability allows applications to:
- Snapshot intermediate multi-turn conversation states without re-evaluating prompt prefixes.
- Persist engine context to disk or cache storage between process restarts.
- Branch generation trajectories deterministically from any checkpointed state.

---

## 2. Binary State Serialization Specification (`LLAMOJO2`)

The serialized binary payload produced by `llama_state_get_data` and read by `llama_state_set_data` follows a deterministic layout:

```
+-------------------------------------------------------------------------------+
|  Header (40 Bytes)                                                            |
|  - uint64: Magic Identifier 0x4C4C414D4F4A4F32 ("LLAMOJO2")                   |
|  - uint64: Current n_tokens                                                   |
|  - uint64: Context max_ctx                                                    |
|  - uint64: Total payload size in bytes                                        |
|  - uint64: 1 if the cache is in multi-sequence (slot-indexed) mode, else 0    |
+-------------------------------------------------------------------------------+
|  Cell Metadata Table (max_ctx * 16 Bytes)                                     |
|  - Array of LlamaKVCell { pos: int32, seq_id: int32, seq_mask: uint64 }       |
+-------------------------------------------------------------------------------+
|  K Cache F32 Tensor (n_layer_kv * max_ctx * kv_dim * 4 Bytes)                 |
+-------------------------------------------------------------------------------+
|  V Cache F32 Tensor (n_layer_kv * max_ctx * kv_dim * 4 Bytes)                 |
+-------------------------------------------------------------------------------+
|  Optional Quantized Q8 Buffers (if active)                                    |
|  - K Cache Q8_0 Buffer                                                        |
|  - V Cache Q8_0 Buffer                                                        |
+-------------------------------------------------------------------------------+
```

Total state size is computed dynamically:
$$\text{StateSize} = 40 + (16 \times \text{max\_ctx}) + 2 \times (\text{n\_layer\_kv} \times \text{max\_ctx} \times \text{kv\_dim} \times 4) + [Q8\_buffers]$$

`llama_state_set_data` returns 0 and leaves the context unchanged when the format version or the context
shape (`max_ctx`, layers, KV width, KV type) differs. States saved in the earlier `LLAMOJOS` format are
rejected: they held incomplete cell metadata, so the prompt has to be evaluated again.

---

## 3. C-ABI Interface

The following C functions are exported by `libllamojo.so`:

```mojo
@export
def llama_state_get_size(ctx: llama_context_p) abi("c") -> UInt64

@export
def llama_state_get_data(ctx: llama_context_p, dst: BytePtr, size: UInt64) abi("c") -> UInt64

@export
def llama_state_set_data(ctx: llama_context_p, src: BytePtr, size: UInt64) abi("c") -> UInt64
```

---

## 4. Python API (`llamojo.LlamaState`)

### `LlamaState` Container

```python
class LlamaState:
    input_ids: Sequence[int]
    scores: Any
    n_tokens: int
    llama_state: bytes
    llama_state_size: int
    seed: int
```

### Python Methods on `Llama`

- `llm.save_state() -> LlamaState`: Serializes the current context memory and returns a `LlamaState` instance.
- `llm.load_state(state: LlamaState) -> None`: Restores the context memory, active token history, and seed.

### Usage Example

```python
from llamojo import Llama

llm = Llama(model_path="data/smollm2-135m-q4_k_m.gguf", n_ctx=512)

# 1. Evaluate prompt
prompt = "The capital of France is"
tokens = llm.tokenize(prompt, add_bos=True)
llm.eval(tokens)

# 2. Checkpoint state
state = llm.save_state()

# 3. Sample continuation
tok1 = llm.sample(temp=0.0)
print("Continuation 1:", llm.token_to_piece(tok1))  # ' Paris'

# 4. Wipe context
llm.reset()

# 5. Restore state
llm.load_state(state)

# 6. Sample continuation from restored state
tok2 = llm.sample(temp=0.0)
print("Continuation 2:", llm.token_to_piece(tok2))  # ' Paris'
assert tok1 == tok2
```


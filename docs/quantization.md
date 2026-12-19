---
title: "GGUF Quantizer"
type: "reference"
status: "Completed"
description: "Which formats llamojo can write, how to convert a model, how the quantizers work, and how they are checked against ggml."
tags: [quantization, gguf, q4_0, q5_0, q8_0, q4_k, q6_k, ggml-parity]
timestamp: 2026-12-19T00:00:00Z
---

# GGUF quantizer

`llama_model_quantize` ([quantize.mojo](../src/llamojo/quantize.mojo)) converts an F32, F16 or BF16 GGUF file to a
smaller format. The weights it writes in Q4_0, Q5_0, Q4_K and Q6_K decode to the same values as ggml's reference
quantizers.

> **Files written before 2026-12-19 must be made again.** Q4_0, Q4_K and Q6_K files from the earlier quantizer
> decode to wrong values (errors of 2 to 47 times the size of the weights). Q8_0 and Q5_0 files can be read, but are
> less accurate than they should be. Files quantized by llama.cpp are not affected.

## Use

```bash
mojo run -I src -I vendor/llama2.mojo -I vendor/MojoLlama/src tools/llama_quantize.mojo model-bf16.gguf model-q8_0.gguf 8
```

```mojo
var params = llama_model_quantize_default_params()   # Q4_K, token embedding in F16
params.ftype = GGMLType.Q8_0
params.token_embedding_type = GGMLType.Q8_0
var result = llama_model_quantize("model-bf16.gguf", "model-q8_0.gguf", params)   # 0: success, 1: error
```

| Format | `ftype` | Bytes per block | Values per block | Bits per weight |
|---|---:|---:|---:|---:|
| Q4_0 | 2 | 18 | 32 | 4.5 |
| Q5_0 | 6 | 22 | 32 | 5.5 |
| Q8_0 | 8 | 34 | 32 | 8.5 |
| Q4_K | 12 | 144 | 256 | 4.5 |
| Q6_K | 14 | 210 | 256 | 6.5625 |

F32 (0) and F16 (1) are also accepted. Any other type returns 1 and writes nothing. Q5_K, for example, used to be
written as F32 under a Q5_K label.

## What happens to each tensor

1. Input tensors must be F32, F16 or BF16. A file that is already quantized is refused.
2. Only tensors with at least two dimensions and 512 values are quantized. The others, such as norms, keep their
   type; BF16 becomes F32.
3. `token_embd.weight` gets `token_embedding_type` when that is F32, F16 or Q8_0. **The default is F16**, so set it
   to Q8_0 for a smaller file (the command line tool always uses the default). With any other value it is treated like the other tensors.
4. If the row length is not a multiple of the block size, the tensor falls back: Q4_K and Q6_K to Q5_0, and to F32
   if 32 does not divide the row length either. The 32-value formats fall back to F32.

All metadata is copied, including boolean arrays such as Gemma 4's `sliding_window_pattern`. Only
`general.file_type` and `general.quantization_version` are set anew.

`ftype` and `token_embedding_type` are the only fields of `llama_model_quantize_params` that are used. The others
exist to match `llama.h`.

## How it works

Each format has one function per block (`_q4_0_block`, `_q4_k_block`, ...), and a public function per row
(`quantize_q4_0_row`, ...) that runs on the calling thread. `llama_model_quantize` spreads the rows of a tensor over
the cores. One tensor at a time is held in memory as F32.

| Format | Scale |
|---|---|
| Q4_0, Q5_0 | From the value with the largest magnitude, keeping its sign |
| Q8_0 | Largest magnitude / 127 |
| Q4_K | Scale and offset per 32 values: 21 candidates, smallest weighted squared error (`make_qkx2_quants`) |
| Q6_K | Scale per 16 values: 19 candidates, error weighted by the squared value (`make_qx_quants`) |

Two details matter when changing this code:

- **Use `round()` for ties.** ggml rounds by adding 1.5 · 2²³. Mojo fuses that addition with the multiplication
  before it, which rounds some ties the other way.
- **Values are fitted to the scale as stored** (F16, or 6 and 8 bits), not to the exact one. `_store_f16` returns the
  value that a reader will see.

## Checks

`tests/test_quantize.mojo`:

- **Same values as ggml** for Q4_0, Q5_0, Q4_K and Q6_K, on 7,680 values that include outliers, zeros, constant blocks,
  one-sided blocks and very small scales. The expected blocks are in `tests/fixtures/ggml_quants.bin`.
- The decoded values are close to the originals, and nothing is written past the end of a row.
- Q8_0 and F16 round to nearest. These two are not compared with ggml.
- BF16 input and boolean arrays are converted correctly, and a type without a quantizer is refused.

`python tools/gen_quant_fixture.py <llama.cpp checkout>` makes the fixture again by compiling ggml's C code with gcc.

On Gemma 4 E2B (2.45B parameters, BF16 to Q8_0), the conversion takes 1 min 9 s with 2 workers on a busy machine. The
Q8_0 model picks the same most likely token as the BF16 one at 630 of 640 positions.

## Known limits

- No quantizer for Q2_K, Q3_K, Q4_1, Q5_K or MXFP4, and no importance matrix.
- `dequantize_row` writes zeros, without an error, for types it does not know, such as Q5_K. A model whose token
  embedding is stored in Q5_K would therefore load and give wrong results.

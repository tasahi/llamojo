# Phase 1: TimesFM 2.5 GGUF v3 Specification & Loader

## 1. Overview

Phase 1 establishes the canonical **GGUF v3 binary format**, **Hugging Face conversion tooling**, and **pure Mojo config/weight loader** for **Google TimesFM 2.5 (200M)** (`google/timesfm-2.5-200m-pytorch`).

Deliverables:
- [`tools/convert_timesfm_to_gguf.py`](../../tools/convert_timesfm_to_gguf.py): Converts Hugging Face TimesFM 2.5 checkpoints (online or local directory) and generates miniature synthetic models (`--synthetic`) in `f32`, `f16`, or `q8_0`.
- [`src/llamojo/timesfm/config.mojo`](../../src/llamojo/timesfm/config.mojo): `TimesFMConfig` hyperparameter & GGUF metadata parser.
- [`src/llamojo/timesfm/loader.mojo`](../../src/llamojo/timesfm/loader.mojo): Zero-copy `mmap` tensor binder (`TimesFMModelWeights`, `load_timesfm_weights`).
- [`tests/test_timesfm_phase1.mojo`](../../tests/test_timesfm_phase1.mojo): Phase 1 unit tests.

---

## 2. GGUF v3 Metadata Schema

| GGUF Key | Type | Description | Reference Value (200M) |
| :--- | :--- | :--- | :--- |
| `general.architecture` | `STRING` | Architecture identifier | `"timesfm"` |
| `general.name` | `STRING` | Model name | `"timesfm-2.5-200m-pytorch"` |
| `timesfm.context_length` | `UINT32` | Maximum context length | `16384` |
| `timesfm.patch_length` | `UINT32` | Input patch size | `32` |
| `timesfm.horizon_length` | `UINT32` | Point output patch length | `128` |
| `timesfm.quantile_horizon_length` | `UINT32` | Continuous quantile head horizon | `1024` |
| `timesfm.hidden_size` | `UINT32` | Transformer hidden dimension | `1280` |
| `timesfm.intermediate_size` | `UINT32` | FFN intermediate dimension | `1280` |
| `timesfm.num_hidden_layers` | `UINT32` | Number of decoder layers | `20` |
| `timesfm.num_attention_heads` | `UINT32` | Number of attention heads | `16` |
| `timesfm.head_dim` | `UINT32` | Per-head dimension | `80` |
| `timesfm.rms_norm_eps` | `FLOAT32` | RMSNorm epsilon | `1e-6` |
| `timesfm.quantiles` | `ARRAY[FLOAT32]` | Quantile levels | `[0.1, 0.2, ..., 0.9]` |

---

## 3. Canonical Tensor Mapping

| Upstream Hugging Face Tensor | Canonical GGUF Tensor Name |
| :--- | :--- |
| `tokenizer.{hidden_layer,output_layer,residual_layer}.{weight,bias}` | `timesfm.tokenizer.{hidden,output,residual}.{weight,bias}` |
| `stacked_xf.{i}.attn.qkv_proj.weight` | `blk.{i}.attn.qkv.weight` |
| `stacked_xf.{i}.attn.out.weight` | `blk.{i}.attn.out.weight` |
| `stacked_xf.{i}.attn.query_ln.scale` | `blk.{i}.attn.q_norm.weight` |
| `stacked_xf.{i}.attn.key_ln.scale` | `blk.{i}.attn.k_norm.weight` |
| `stacked_xf.{i}.attn.per_dim_scale.per_dim_scale` | `blk.{i}.attn.per_dim_scale.weight` |
| `stacked_xf.{i}.{pre_attn_ln,post_attn_ln,pre_ff_ln,post_ff_ln}.scale` | `blk.{i}.{pre_attn_norm,post_attn_norm,pre_ff_norm,post_ff_norm}.weight` |
| `stacked_xf.{i}.{ff0,ff1}.weight` | `blk.{i}.{ff0,ff1}.weight` |
| `output_projection_point.{hidden_layer,output_layer,residual_layer}.weight` | `timesfm.head_point.{hidden,output,residual}.weight` |
| `output_projection_quantiles.{hidden_layer,output_layer,residual_layer}.weight` | `timesfm.head_quantiles.{hidden,output,residual}.weight` |

---

## 4. Converter Usage

```bash
# Synthetic model for unit tests
python tools/convert_timesfm_to_gguf.py --synthetic --out /tmp/timesfm_synthetic_f32.gguf

# Real TimesFM 2.5 (200M) from Hugging Face in Q8_0
python tools/convert_timesfm_to_gguf.py \
  --model-id google/timesfm-2.5-200m-pytorch \
  --out models/timesfm_2.5_200m_q8_0.gguf \
  --precision q8_0
```

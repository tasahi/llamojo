#!/usr/bin/env python3
""" Convert Google TimesFM 2.5 (200M) models to GGUF v3 format.

Supports:
1. Converting Hugging Face pretrained models (e.g. `google/timesfm-2.5-200m-pytorch`)
   from either a local directory or directly from Hugging Face Hub.
2. Generating synthetic miniature models (`--synthetic`) for fast unit testing and CI.
3. Precision options: `f32` (default), `f16`, or `q8_0`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

try:
    import gguf
except ImportError:
    sys.exit("Error: 'gguf' Python package not found. Install via: pip install gguf")


DEFAULT_QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

HF_TO_GGUF_NAME_MAP = {
    "tokenizer.hidden_layer.weight": "timesfm.tokenizer.hidden.weight",
    "tokenizer.hidden_layer.bias": "timesfm.tokenizer.hidden.bias",
    "tokenizer.output_layer.weight": "timesfm.tokenizer.output.weight",
    "tokenizer.output_layer.bias": "timesfm.tokenizer.output.bias",
    "tokenizer.residual_layer.weight": "timesfm.tokenizer.residual.weight",
    "tokenizer.residual_layer.bias": "timesfm.tokenizer.residual.bias",
    "output_projection_point.hidden_layer.weight": "timesfm.head_point.hidden.weight",
    "output_projection_point.output_layer.weight": "timesfm.head_point.output.weight",
    "output_projection_point.residual_layer.weight": "timesfm.head_point.residual.weight",
    "output_projection_quantiles.hidden_layer.weight": "timesfm.head_quantiles.hidden.weight",
    "output_projection_quantiles.output_layer.weight": "timesfm.head_quantiles.output.weight",
    "output_projection_quantiles.residual_layer.weight": "timesfm.head_quantiles.residual.weight",
}


def map_layer_tensor_name(hf_name: str) -> Optional[str]:
    """ Map a `stacked_xf.{i}.*` Hugging Face tensor name to its canonical GGUF name."""
    m = re.match(r"^stacked_xf\.(\d+)\.(.+)$", hf_name)
    if not m:
        return None
    idx, rest = m.group(1), m.group(2)
    suffix_map = {
        "attn.qkv_proj.weight": "attn.qkv.weight",
        "attn.out.weight": "attn.out.weight",
        "attn.query_ln.scale": "attn.q_norm.weight",
        "attn.key_ln.scale": "attn.k_norm.weight",
        "attn.per_dim_scale.per_dim_scale": "attn.per_dim_scale.weight",
        "pre_attn_ln.scale": "pre_attn_norm.weight",
        "post_attn_ln.scale": "post_attn_norm.weight",
        "pre_ff_ln.scale": "pre_ff_norm.weight",
        "post_ff_ln.scale": "post_ff_norm.weight",
        "ff0.weight": "ff0.weight",
        "ff1.weight": "ff1.weight",
    }
    mapped = suffix_map.get(rest)
    if mapped is None:
        return None
    return f"blk.{idx}.{mapped}"


def _quantize_q8_0(arr: np.ndarray) -> bytes:
    """ Quantize a 2D float32 array to GGML `Q8_0` blocks (block size 32)."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    assert flat.size % 32 == 0, f"Q8_0 requires size multiple of 32, got {flat.size}"
    blocks = flat.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    scales = np.where(amax > 0.0, amax / 127.0, 0.0).astype(np.float16)
    inv_scales = np.where(scales.astype(np.float32) > 0.0, 1.0 / scales.astype(np.float32), 0.0)
    quants = np.clip(np.round(blocks * inv_scales[:, None]), -127, 127).astype(np.int8)

    out = bytearray()
    for s, q in zip(scales, quants):
        out.extend(s.tobytes())
        out.extend(q.tobytes())
    return bytes(out)


def write_timesfm_gguf(
        output_path: str,
        config: Dict[str, Any],
        tensors: Dict[str, np.ndarray],
        model_name: str = "timesfm",
        out_type: str = "f32",
    ) -> None:
    """ Serialize TimesFM metadata and tensors into a GGUF v3 file."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(output_path, "timesfm")

    writer.add_name(model_name)
    writer.add_description("Google TimesFM 2.5 Time-Series Foundation Model in GGUF format")
    writer.add_uint32("timesfm.context_length", int(config.get("context_length", 16384)))
    writer.add_uint32("timesfm.patch_length", int(config.get("patch_length", 32)))
    writer.add_uint32("timesfm.horizon_length", int(config.get("horizon_length", 128)))
    writer.add_uint32("timesfm.quantile_horizon_length", int(config.get("quantile_horizon_length", 1024)))
    writer.add_uint32("timesfm.hidden_size", int(config.get("hidden_size", 1280)))
    writer.add_uint32("timesfm.intermediate_size", int(config.get("intermediate_size", 1280)))
    writer.add_uint32("timesfm.num_hidden_layers", int(config.get("num_hidden_layers", 20)))
    writer.add_uint32("timesfm.num_attention_heads", int(config.get("num_attention_heads", 16)))
    writer.add_uint32("timesfm.head_dim", int(config.get("head_dim", 80)))
    writer.add_float32("timesfm.rms_norm_eps", float(config.get("rms_norm_eps", 1e-6)))
    quantiles = [float(q) for q in config.get("quantiles", DEFAULT_QUANTILES)]
    writer.add_array("timesfm.quantiles", quantiles)

    print(f"Writing {len(tensors)} tensors with precision '{out_type}'...")
    for name, arr in tensors.items():
        data = np.ascontiguousarray(arr, dtype=np.float32)
        is_2d_weight = data.ndim == 2 and name.endswith(".weight")
        if out_type == "q8_0" and is_2d_weight and data.shape[-1] % 32 == 0:
            q_bytes = _quantize_q8_0(data)
            q_arr = np.frombuffer(q_bytes, dtype=np.uint8).reshape(data.shape[0], -1)
            writer.add_tensor(name, q_arr, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        elif out_type == "f16" and is_2d_weight:
            f16_arr = data.astype(np.float16)
            writer.add_tensor(name, f16_arr, raw_dtype=gguf.GGMLQuantizationType.F16)
        else:
            writer.add_tensor(name, data, raw_dtype=gguf.GGMLQuantizationType.F32)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"Successfully generated GGUF model: {output_path}")


def create_synthetic_model(output_path: str, out_type: str = "f32") -> None:
    """ Generate a miniature 2-layer synthetic TimesFM GGUF model for unit testing."""
    rng = np.random.RandomState(42)
    d_model = 64
    intermediate_size = 64
    num_layers = 2
    num_heads = 2
    head_dim = 32
    patch_len = 32
    horizon_len = 128
    q_horizon_len = 256
    n_channels = 1 + len(DEFAULT_QUANTILES)  # 10

    config = {
        "context_length": 512,
        "patch_length": patch_len,
        "horizon_length": horizon_len,
        "quantile_horizon_length": q_horizon_len,
        "hidden_size": d_model,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "quantiles": DEFAULT_QUANTILES,
    }

    tensors: Dict[str, np.ndarray] = {}
    # Tokenizer ResidualBlock: [64 -> d_model]
    tensors["timesfm.tokenizer.hidden.weight"] = rng.randn(d_model, patch_len * 2).astype(np.float32) * 0.02
    tensors["timesfm.tokenizer.hidden.bias"] = np.zeros(d_model, dtype=np.float32)
    tensors["timesfm.tokenizer.output.weight"] = rng.randn(d_model, d_model).astype(np.float32) * 0.02
    tensors["timesfm.tokenizer.output.bias"] = np.zeros(d_model, dtype=np.float32)
    tensors["timesfm.tokenizer.residual.weight"] = rng.randn(d_model, patch_len * 2).astype(np.float32) * 0.02
    tensors["timesfm.tokenizer.residual.bias"] = np.zeros(d_model, dtype=np.float32)

    for i in range(num_layers):
        p = f"blk.{i}."
        tensors[p + "pre_attn_norm.weight"] = np.ones(d_model, dtype=np.float32)
        tensors[p + "post_attn_norm.weight"] = np.ones(d_model, dtype=np.float32)
        tensors[p + "pre_ff_norm.weight"] = np.ones(d_model, dtype=np.float32)
        tensors[p + "post_ff_norm.weight"] = np.ones(d_model, dtype=np.float32)
        tensors[p + "attn.qkv.weight"] = rng.randn(d_model * 3, d_model).astype(np.float32) * 0.02
        tensors[p + "attn.out.weight"] = rng.randn(d_model, d_model).astype(np.float32) * 0.02
        tensors[p + "attn.q_norm.weight"] = np.ones(head_dim, dtype=np.float32)
        tensors[p + "attn.k_norm.weight"] = np.ones(head_dim, dtype=np.float32)
        tensors[p + "attn.per_dim_scale.weight"] = np.zeros(head_dim, dtype=np.float32)
        tensors[p + "ff0.weight"] = rng.randn(intermediate_size, d_model).astype(np.float32) * 0.02
        tensors[p + "ff1.weight"] = rng.randn(d_model, intermediate_size).astype(np.float32) * 0.02

    # Output heads
    pt_out = horizon_len * n_channels
    tensors["timesfm.head_point.hidden.weight"] = rng.randn(d_model, d_model).astype(np.float32) * 0.02
    tensors["timesfm.head_point.output.weight"] = rng.randn(pt_out, d_model).astype(np.float32) * 0.02
    tensors["timesfm.head_point.residual.weight"] = rng.randn(pt_out, d_model).astype(np.float32) * 0.02

    q_out = q_horizon_len * n_channels
    tensors["timesfm.head_quantiles.hidden.weight"] = rng.randn(d_model, d_model).astype(np.float32) * 0.02
    tensors["timesfm.head_quantiles.output.weight"] = rng.randn(q_out, d_model).astype(np.float32) * 0.02
    tensors["timesfm.head_quantiles.residual.weight"] = rng.randn(q_out, d_model).astype(np.float32) * 0.02

    write_timesfm_gguf(
        output_path=output_path,
        config=config,
        tensors=tensors,
        model_name="timesfm-synthetic",
        out_type=out_type,
    )


def _download_hf_file(repo_id: str, filename: str, dest_dir: Path) -> Path:
    """ Download a file from Hugging Face Hub using `huggingface_hub` or `urllib`."""
    try:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo_id=repo_id, filename=filename))
    except ImportError:
        import urllib.request

        dest_dir.mkdir(parents=True, exist_ok=True)
        out_file = dest_dir / filename
        url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
        req = urllib.request.Request(url, headers={"User-Agent": "llamojo-timesfm-converter/1.0"})
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(req, timeout=180) as resp, open(out_file, "wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        return out_file


def _load_safetensors_dict(weights_file: Path) -> Dict[str, np.ndarray]:
    """ Load all tensors from a `.safetensors` file using `safetensors` or `llamojo.safetensors`."""
    tensors: Dict[str, np.ndarray] = {}
    try:
        from safetensors import safe_open

        with safe_open(weights_file, framework="numpy") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
        return tensors
    except ImportError:
        repo_python = str(Path(__file__).resolve().parent.parent / "python")
        if repo_python not in sys.path:
            sys.path.insert(0, repo_python)
        from llamojo.safetensors import SafetensorsFile

        sf = SafetensorsFile(str(weights_file))
        try:
            for k in sf.tensor_names():
                tensors[k] = sf.get_tensor(k)
        finally:
            sf.close()
        return tensors


def convert_hf_model(model_source: str, output_path: str, out_type: str = "f32") -> None:
    """ Convert a Hugging Face TimesFM repository or local directory to GGUF."""
    source_path = Path(model_source)
    tmp_dir: Optional[tempfile.TemporaryDirectory[str]] = None
    try:
        if source_path.is_dir() and (source_path / "config.json").exists():
            config_file = source_path / "config.json"
            weights_file = source_path / "model.safetensors"
        else:
            print(f"Fetching from Hugging Face Hub: {model_source}...")
            tmp_dir = tempfile.TemporaryDirectory()
            dl_dir = Path(tmp_dir.name)
            config_file = _download_hf_file(model_source, "config.json", dl_dir)
            weights_file = _download_hf_file(model_source, "model.safetensors", dl_dir)

        with open(config_file, "r", encoding="utf-8") as f:
            config = json.load(f)

        print(f"Reading weights from {weights_file}...")
        raw_tensors = _load_safetensors_dict(weights_file)
        tensors: Dict[str, np.ndarray] = {}
        for k, arr in raw_tensors.items():
            if k in HF_TO_GGUF_NAME_MAP:
                tensors[HF_TO_GGUF_NAME_MAP[k]] = arr
            else:
                mapped = map_layer_tensor_name(k)
                if mapped:
                    tensors[mapped] = arr
                else:
                    print(f"Warning: unmapped tensor '{k}' (shape={arr.shape})")

        model_name = Path(model_source).name or "timesfm"
        write_timesfm_gguf(
            output_path=output_path,
            config=config,
            tensors=tensors,
            model_name=model_name,
            out_type=out_type,
        )
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()


def main() -> None:
    """ Parse CLI arguments and run TimesFM GGUF conversion."""
    parser = argparse.ArgumentParser(description="Convert TimesFM 2.5 model to GGUF format.")
    parser.add_argument("--model-id", type=str, default=None, help="Hugging Face repo ID (e.g. google/timesfm-2.5-200m-pytorch)")
    parser.add_argument("--model-dir", type=str, default=None, help="Local directory with config.json and model.safetensors")
    parser.add_argument("--synthetic", action="store_true", help="Generate miniature synthetic model for testing")
    parser.add_argument("--out", type=str, required=True, help="Output GGUF file path")
    parser.add_argument("--precision", choices=["f32", "f16", "q8_0"], default="f32", help="Weight precision")

    args = parser.parse_args()
    if args.synthetic:
        create_synthetic_model(args.out, out_type=args.precision)
    elif args.model_dir:
        convert_hf_model(args.model_dir, args.out, out_type=args.precision)
    elif args.model_id:
        convert_hf_model(args.model_id, args.out, out_type=args.precision)
    else:
        parser.error("Must specify one of --model-id, --model-dir, or --synthetic")


if __name__ == "__main__":
    main()

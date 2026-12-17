""" Converter utility: Hugging Face Safetensors checkpoint directory to GGUF format."""

from __future__ import annotations

import json
import os
import struct
from typing import Any, Dict, List, Optional

import numpy as np

from .safetensors import load_safetensors_dir
from .weight_maps import hf_to_gguf_name, permute_rope_hf_to_ggml


GGUF_MAGIC = 0x46554747  # "GGUF" in little endian
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF Value Types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

# GGML Tensor Types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8


def _align_offset(offset: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    """ Round `offset` up to the next multiple of `alignment`."""
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _pack_str(s: str) -> bytes:
    """ Serialize `s` as a uint64 length-prefixed UTF-8 GGUF string."""
    encoded = s.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _pack_str_array(items: List[str]) -> bytes:
    """ Serialize a list of strings as a GGUF_TYPE_ARRAY of GGUF_TYPE_STRING."""
    buf = bytearray()
    buf.extend(struct.pack("<I", GGUF_TYPE_STRING))
    buf.extend(struct.pack("<Q", len(items)))
    for s in items:
        buf.extend(_pack_str(s))
    return bytes(buf)


def _pack_i32_array(items: List[int]) -> bytes:
    """ Serialize a list of ints as a GGUF_TYPE_ARRAY of GGUF_TYPE_INT32."""
    buf = bytearray()
    buf.extend(struct.pack("<I", GGUF_TYPE_INT32))
    buf.extend(struct.pack("<Q", len(items)))
    for v in items:
        buf.extend(struct.pack("<i", int(v)))
    return bytes(buf)


def _resolve_token_id(
    tok_val: Any,
    token_to_id: Dict[str, int],
) -> Optional[int]:
    """ Resolve a token string or `{"content": ...}` dict to its integer ID."""
    if tok_val is None:
        return None
    if isinstance(tok_val, dict):
        tok_val = tok_val.get("content")
    if isinstance(tok_val, str) and tok_val in token_to_id:
        return token_to_id[tok_val]
    return None


def _has_individual_digits_pretokenizer(pre_tok: Any) -> bool:
    """ Return True if a Hugging Face `tokenizer.json` pre_tokenizer splits individual digits."""
    if not isinstance(pre_tok, dict):
        return False
    if pre_tok.get("type") == "Digits" and pre_tok.get("individual_digits", False):
        return True
    for sub in pre_tok.get("pretokenizers", []):
        if _has_individual_digits_pretokenizer(sub):
            return True
    return False


def _extract_hf_tokenizer_metadata(
    model_dir: str,
    cfg: Dict[str, Any],
    vocab_size: int,
    custom_tokens: Optional[List[str]],
) -> Dict[str, Any]:
    """ Extract GGUF tokenizer metadata from `tokenizer.json` and `tokenizer_config.json`."""
    tok_json_path = os.path.join(model_dir, "tokenizer.json")
    tok_cfg_path = os.path.join(model_dir, "tokenizer_config.json")
    special_map_path = os.path.join(model_dir, "special_tokens_map.json")

    tok_json: Optional[Dict[str, Any]] = None
    if os.path.isfile(tok_json_path):
        with open(tok_json_path, "r", encoding="utf-8") as f:
            tok_json = json.load(f)

    tok_cfg: Dict[str, Any] = {}
    if os.path.isfile(tok_cfg_path):
        with open(tok_cfg_path, "r", encoding="utf-8") as f:
            tok_cfg = json.load(f)

    special_map: Dict[str, Any] = {}
    if os.path.isfile(special_map_path):
        with open(special_map_path, "r", encoding="utf-8") as f:
            special_map = json.load(f)

    if tok_json is None and custom_tokens is None:
        return {
            "tokens": [f"tok_{i}" for i in range(vocab_size)],
            "merges": [],
            "token_types": None,
            "tokenizer_model": None,
            "pre_type": None,
            "add_bos_token": None,
            "add_space_prefix": None,
            "bos_token_id": cfg.get("bos_token_id"),
            "eos_token_id": cfg.get("eos_token_id"),
            "unk_token_id": cfg.get("unk_token_id"),
            "pad_token_id": cfg.get("pad_token_id"),
            "chat_template": None,
        }

    if custom_tokens is not None:
        tokens = list(custom_tokens)
        token_to_id = {t: i for i, t in enumerate(tokens)}
        merges: List[str] = []
        token_types: Optional[List[int]] = None
        tokenizer_model: Optional[str] = None
        pre_type: Optional[str] = None
    else:
        assert tok_json is not None
        model_sec = tok_json.get("model", {})
        vocab_map: Dict[str, int] = model_sec.get("vocab", {})
        added_tokens: List[Dict[str, Any]] = tok_json.get("added_tokens", [])

        max_id = max(vocab_map.values()) if vocab_map else -1
        for at in added_tokens:
            if isinstance(at.get("id"), int) and at["id"] > max_id:
                max_id = at["id"]
        total_vocab = max(vocab_size, max_id + 1)

        tokens = [f"tok_{i}" for i in range(total_vocab)]
        token_types = [1] * total_vocab  # 1 = NORMAL
        token_to_id = {}

        for tok_str, tid in vocab_map.items():
            if 0 <= tid < total_vocab:
                tokens[tid] = tok_str
                token_to_id[tok_str] = tid

        for at in added_tokens:
            tid = at.get("id")
            content = at.get("content")
            if isinstance(tid, int) and 0 <= tid < total_vocab and isinstance(content, str):
                tokens[tid] = content
                token_to_id[content] = tid
                token_types[tid] = 3 if at.get("special", False) else 4

        raw_merges = model_sec.get("merges", [])
        merges = []
        for m in raw_merges:
            if isinstance(m, str):
                merges.append(m)
            elif isinstance(m, (list, tuple)) and len(m) == 2:
                merges.append(f"{m[0]} {m[1]}")

        pre_tok = tok_json.get("pre_tokenizer") or {}
        dec = tok_json.get("decoder") or {}
        is_bpe = model_sec.get("type") == "BPE" or pre_tok.get("type") == "ByteLevel" or dec.get("type") == "ByteLevel"
        tokenizer_model = "gpt2" if is_bpe else "llama"

        name_hint = f"{cfg.get('_name_or_path', '')} {cfg.get('model_type', '')}".lower()
        if _has_individual_digits_pretokenizer(pre_tok) or "smollm" in name_hint:
            pre_type = "smollm"
        else:
            pre_type = None

    add_bos_default = False if tokenizer_model == "gpt2" else True
    add_space_default = False if tokenizer_model == "gpt2" else True
    add_bos_token = tok_cfg.get("add_bos_token", add_bos_default) if (tok_cfg or tokenizer_model) else None
    add_space_prefix = tok_cfg.get("add_prefix_space", add_space_default) if (tok_cfg or tokenizer_model) else None

    bos_id = cfg.get("bos_token_id")
    if bos_id is None:
        bos_id = _resolve_token_id(tok_cfg.get("bos_token") or special_map.get("bos_token"), token_to_id)

    eos_id = cfg.get("eos_token_id")
    if eos_id is None:
        eos_id = _resolve_token_id(tok_cfg.get("eos_token") or special_map.get("eos_token"), token_to_id)

    unk_id = cfg.get("unk_token_id")
    if unk_id is None:
        unk_id = _resolve_token_id(tok_cfg.get("unk_token") or special_map.get("unk_token"), token_to_id)

    pad_id = cfg.get("pad_token_id")
    if pad_id is None:
        pad_id = _resolve_token_id(tok_cfg.get("pad_token") or special_map.get("pad_token"), token_to_id)

    chat_template = tok_cfg.get("chat_template")
    if not isinstance(chat_template, str):
        chat_template = None

    return {
        "tokens": tokens,
        "merges": merges,
        "token_types": token_types,
        "tokenizer_model": tokenizer_model,
        "pre_type": pre_type,
        "add_bos_token": add_bos_token,
        "add_space_prefix": add_space_prefix,
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "unk_token_id": unk_id,
        "pad_token_id": pad_id,
        "chat_template": chat_template,
    }


def convert_safetensors_to_gguf(
    model_dir: str,
    output_gguf_path: str,
    arch: str = "llama",
    custom_tokens: Optional[List[str]] = None,
    rope_layout: str = "ggml",
) -> str:
    """ Convert Hugging Face safetensors directory + config.json to a runnable GGUF file."""
    if rope_layout not in ("ggml", "neox"):
        raise ValueError(f"rope_layout must be 'ggml' or 'neox', got {rope_layout!r}")
    model_dir = os.path.abspath(model_dir)
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"config.json not found in {model_dir}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    # Load all weights from directory (single or sharded)
    hf_weights = load_safetensors_dir(model_dir)

    # Extract architectural hyperparameters
    hidden_dim = cfg.get("hidden_size", 768)
    intermediate_dim = cfg.get("intermediate_size", 2048)
    n_heads = cfg.get("num_attention_heads", 12)
    n_kv_heads = cfg.get("num_key_value_heads", n_heads)
    n_layers = cfg.get("num_hidden_layers", 12)
    vocab_size = cfg.get("vocab_size", 32000)
    norm_eps = cfg.get("rms_norm_eps", 1e-5)
    rope_theta = cfg.get("rope_theta", 10000.0)
    head_dim = hidden_dim // n_heads

    # Map and translate weights to internal GGUF format
    gguf_tensors: Dict[str, np.ndarray] = {}
    for hf_name, tensor in hf_weights.items():
        gguf_name = hf_to_gguf_name(hf_name, arch=arch)
        if gguf_name is None:
            continue

        # Convert to float32 if in float16/bfloat16
        if tensor.dtype != np.float32:
            tensor = tensor.astype(np.float32)

        # Apply RoPE permutation to Q and K projections if using GGML layout
        if rope_layout == "ggml" and ("attn_q.weight" in gguf_name or "attn_k.weight" in gguf_name):
            heads = n_heads if "attn_q" in gguf_name else n_kv_heads
            tensor = permute_rope_hf_to_ggml(tensor, n_heads=heads, head_dim=head_dim)

        gguf_tensors[gguf_name] = tensor

    # Respect tie_word_embeddings: only duplicate output.weight when embeddings are untied
    if (
        "output.weight" not in gguf_tensors
        and "token_embd.weight" in gguf_tensors
        and not cfg.get("tie_word_embeddings", False)
    ):
        gguf_tensors["output.weight"] = gguf_tensors["token_embd.weight"]

    # Determine effective vocab_size (handles SFT-resized embeddings)
    if "token_embd.weight" in gguf_tensors:
        vocab_size = max(vocab_size, int(gguf_tensors["token_embd.weight"].shape[0]))

    tok_meta = _extract_hf_tokenizer_metadata(model_dir, cfg, vocab_size, custom_tokens)
    tokens = tok_meta["tokens"]
    vocab_size = len(tokens)

    # Assemble GGUF binary
    header_buf = bytearray()
    header_buf.extend(struct.pack("<I", GGUF_MAGIC))
    header_buf.extend(struct.pack("<I", GGUF_VERSION))
    header_buf.extend(struct.pack("<Q", len(gguf_tensors)))  # n_tensors

    # Count KV pairs
    kv_items = [
        ("general.architecture", GGUF_TYPE_STRING, _pack_str(arch)),
        ("general.name", GGUF_TYPE_STRING, _pack_str(cfg.get("model_type", arch))),
        (f"{arch}.context_length", GGUF_TYPE_UINT32, struct.pack("<I", cfg.get("max_position_embeddings", 2048))),
        (f"{arch}.embedding_length", GGUF_TYPE_UINT32, struct.pack("<I", hidden_dim)),
        (f"{arch}.feed_forward_length", GGUF_TYPE_UINT32, struct.pack("<I", intermediate_dim)),
        (f"{arch}.block_count", GGUF_TYPE_UINT32, struct.pack("<I", n_layers)),
        (f"{arch}.attention.head_count", GGUF_TYPE_UINT32, struct.pack("<I", n_heads)),
        (f"{arch}.attention.head_count_kv", GGUF_TYPE_UINT32, struct.pack("<I", n_kv_heads)),
        (f"{arch}.rope.freq_base", GGUF_TYPE_FLOAT32, struct.pack("<f", float(rope_theta))),
        (f"{arch}.rope.dimension_count", GGUF_TYPE_UINT32, struct.pack("<I", head_dim)),
        (f"{arch}.rope.type", GGUF_TYPE_INT32, struct.pack("<i", 2 if rope_layout == "neox" else 0)),
        ("general.rope_layout", GGUF_TYPE_STRING, _pack_str(rope_layout)),
        (f"{arch}.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, struct.pack("<f", float(norm_eps))),
        (f"{arch}.vocab_size", GGUF_TYPE_UINT32, struct.pack("<I", vocab_size)),
    ]

    if tok_meta["tokenizer_model"] is not None:
        kv_items.append(("tokenizer.ggml.model", GGUF_TYPE_STRING, _pack_str(tok_meta["tokenizer_model"])))
    if tok_meta["pre_type"] is not None:
        kv_items.append(("tokenizer.ggml.pre", GGUF_TYPE_STRING, _pack_str(tok_meta["pre_type"])))

    kv_items.append(("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, _pack_str_array(tokens)))

    if tok_meta["token_types"] is not None:
        kv_items.append(("tokenizer.ggml.token_type", GGUF_TYPE_ARRAY, _pack_i32_array(tok_meta["token_types"])))
    if tok_meta["merges"]:
        kv_items.append(("tokenizer.ggml.merges", GGUF_TYPE_ARRAY, _pack_str_array(tok_meta["merges"])))
    if tok_meta["add_bos_token"] is not None:
        kv_items.append(("tokenizer.ggml.add_bos_token", GGUF_TYPE_BOOL, struct.pack("<?", bool(tok_meta["add_bos_token"]))))
    if tok_meta["add_space_prefix"] is not None:
        kv_items.append(("tokenizer.ggml.add_space_prefix", GGUF_TYPE_BOOL, struct.pack("<?", bool(tok_meta["add_space_prefix"]))))
    if tok_meta["bos_token_id"] is not None and int(tok_meta["bos_token_id"]) >= 0:
        kv_items.append(("tokenizer.ggml.bos_token_id", GGUF_TYPE_UINT32, struct.pack("<I", int(tok_meta["bos_token_id"]))))
    if tok_meta["eos_token_id"] is not None and int(tok_meta["eos_token_id"]) >= 0:
        kv_items.append(("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, struct.pack("<I", int(tok_meta["eos_token_id"]))))
    if tok_meta["unk_token_id"] is not None and int(tok_meta["unk_token_id"]) >= 0:
        kv_items.append(("tokenizer.ggml.unknown_token_id", GGUF_TYPE_UINT32, struct.pack("<I", int(tok_meta["unk_token_id"]))))
    if tok_meta["pad_token_id"] is not None and int(tok_meta["pad_token_id"]) >= 0:
        kv_items.append(("tokenizer.ggml.padding_token_id", GGUF_TYPE_UINT32, struct.pack("<I", int(tok_meta["pad_token_id"]))))
    if tok_meta["chat_template"] is not None:
        kv_items.append(("tokenizer.chat_template", GGUF_TYPE_STRING, _pack_str(tok_meta["chat_template"])))

    header_buf.extend(struct.pack("<Q", len(kv_items)))  # n_kv

    # Write KV entries
    for key, val_type, payload in kv_items:
        header_buf.extend(_pack_str(key))
        header_buf.extend(struct.pack("<I", val_type))
        header_buf.extend(payload)

    # Compute tensor offsets
    tensor_headers = bytearray()
    tensor_data = bytearray()
    current_data_offset = 0

    sorted_names = sorted(list(gguf_tensors.keys()))
    for name in sorted_names:
        arr = gguf_tensors[name]
        if not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr)
        raw_bytes = arr.tobytes()
        n_dims = len(arr.shape)

        # In GGUF ne[0] is fastest / inner dimension (reverse of numpy shape)
        shape_reversed = list(reversed(arr.shape))

        tensor_headers.extend(_pack_str(name))
        tensor_headers.extend(struct.pack("<I", n_dims))
        for d in shape_reversed:
            tensor_headers.extend(struct.pack("<Q", int(d)))
        tensor_headers.extend(struct.pack("<I", GGML_TYPE_F32))
        tensor_headers.extend(struct.pack("<Q", current_data_offset))

        # Append to tensor data with alignment padding
        tensor_data.extend(raw_bytes)
        padded_offset = _align_offset(current_data_offset + len(raw_bytes))
        pad_len = padded_offset - (current_data_offset + len(raw_bytes))
        if pad_len > 0:
            tensor_data.extend(b"\x00" * pad_len)
        current_data_offset = padded_offset

    header_buf.extend(tensor_headers)

    # Write full GGUF file
    os.makedirs(os.path.dirname(os.path.abspath(output_gguf_path)), exist_ok=True)
    with open(output_gguf_path, "wb") as f:
        f.write(header_buf)
        header_end = f.tell()
        data_start = _align_offset(header_end, GGUF_DEFAULT_ALIGNMENT)
        pad = data_start - header_end
        if pad > 0:
            f.write(b"\x00" * pad)
        f.write(tensor_data)

    return output_gguf_path


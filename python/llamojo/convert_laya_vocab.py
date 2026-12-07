""" Convert a Laya checkpoint's tokenizer to a vocabulary-only GGUF for llamojo.

Laya multilingual ships a Hugging Face `tokenizer/tokenizer.json` (mmBERT / Gemma-2 BPE:
`Replace(" " -> "▁")` normalizer, `Metaspace(prepend_scheme="always", split=True)`
pre-tokenizer, merge-rank BPE with byte fallback). This writes the pieces llamojo's
`llama_vocab(GGUFContext)` reads:

    tokenizer.ggml.model = "mmbert", tokenizer.ggml.pre = "metaspace"
    tokenizer.ggml.tokens / token_type / merges, special ids (bos=cls, eos=sep, unk, pad, mask)
    tokenizer.ggml.add_space_prefix = true

plus the `rl_agent_config.json` values `llamojo.laya_prompt` needs (laya.max_len,
laya.head_max_len, laya.temperature).

Usage:
    python convert_laya_vocab.py <laya_checkpoint_dir> <out.gguf>
"""

import json
import os
import sys

import gguf


def convert(model_dir: str, out_path: str) -> None:
    """ Write a vocabulary-only GGUF file from a Laya checkpoint directory."""
    tok_dir = os.path.join(model_dir, "tokenizer")
    with open(os.path.join(tok_dir, "tokenizer.json"), encoding="utf-8") as f:
        tj = json.load(f)
    with open(os.path.join(tok_dir, "tokenizer_config.json"), encoding="utf-8") as f:
        tcfg = json.load(f)
    cfg_path = os.path.join(model_dir, "rl_agent_config.json")
    agent_cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            agent_cfg = json.load(f)

    model = tj["model"]
    if model.get("type") != "BPE":
        raise ValueError("expected a BPE tokenizer.json, got %r" % model.get("type"))
    pre = tj.get("pre_tokenizer") or {}
    if pre.get("type") != "Metaspace" or pre.get("prepend_scheme") != "always" or not pre.get("split", False):
        raise ValueError("expected Metaspace(prepend_scheme='always', split=True), got %r" % pre)

    vocab = model["vocab"]
    n = max(vocab.values()) + 1
    tokens = [""] * n
    for piece, idx in vocab.items():
        tokens[idx] = piece
    added = {a["id"]: a for a in tj.get("added_tokens", [])}
    for idx, a in added.items():
        if idx >= n:
            tokens.extend([""] * (idx + 1 - n))
            n = idx + 1
        tokens[idx] = a["content"]

    types = []
    for idx, piece in enumerate(tokens):
        if idx in added:
            types.append(gguf.TokenType.CONTROL if added[idx]["special"] else gguf.TokenType.USER_DEFINED)
        elif len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
            types.append(gguf.TokenType.BYTE)
        elif piece == "":
            types.append(gguf.TokenType.UNUSED)
        else:
            types.append(gguf.TokenType.NORMAL)

    merges = []
    for m in model["merges"]:
        a, b = (m if isinstance(m, list) else m.split(" ", 1))
        if " " in a or " " in b:
            raise ValueError("merge pieces must not contain ASCII spaces: %r" % (m,))
        merges.append(a + " " + b)

    def tid(name):
        """ Look up the token ID for a special token field in `tokenizer_config.json`."""
        piece = tcfg.get(name)
        if isinstance(piece, dict):
            piece = piece.get("content")
        return vocab.get(piece, next((i for i, a in added.items() if a["content"] == piece), None))

    w = gguf.GGUFWriter(out_path, "laya")
    w.add_name("laya-vocab")
    w.add_tokenizer_model("mmbert")
    w.add_tokenizer_pre("metaspace")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_merges(merges)
    w.add_add_space_prefix(True)
    w.add_add_bos_token(True)
    w.add_add_eos_token(True)
    for name, setter in (("cls_token", w.add_bos_token_id), ("sep_token", w.add_eos_token_id),
                         ("unk_token", w.add_unk_token_id), ("pad_token", w.add_pad_token_id),
                         ("mask_token", w.add_mask_token_id)):
        idx = tid(name)
        if idx is None:
            raise ValueError("tokenizer_config.json has no %s" % name)
        setter(idx)
    w.add_uint32("laya.max_len", int(agent_cfg.get("max_len", 512)))
    w.add_uint32("laya.head_max_len", int(agent_cfg.get("head_max_len", 192)))
    w.add_array("laya.temperature", [float(t) for t in agent_cfg.get("temperature", [1.0, 1.0, 1.0])])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("wrote %s: %d tokens, %d merges, %d added tokens" % (out_path, len(tokens), len(merges), len(added)))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    convert(sys.argv[1], sys.argv[2])

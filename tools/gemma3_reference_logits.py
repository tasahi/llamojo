"""Float64 NumPy reference forward pass of Gemma 3 (text), for `tests/test_gemma3.mojo`.

Usage:
    python tools/gemma3_reference_logits.py GGUF TOKENIZER_JSON TEXT_FILE OUT_TSV

Reads the weights from a Gemma 3 GGUF (F16 or F32, which convert to float exactly) and follows the
Hugging Face `Gemma3ForCausalLM` computation:
- token embedding times sqrt(hidden);
- per layer, RMSNorm, then Q/K/V;
- per-head RMSNorm of Q and K;
- NeoX RoPE (base 1e4 on sliding layers, 1e6 on global ones);
- causal attention scaled by query_pre_attn_scalar^-1/2, with a 512 window on the sliding layers;
- the output projection, RMSNorm and a residual add;
- RMSNorm, tanh-GELU gate times up, the down projection, RMSNorm and a residual add;
- a final RMSNorm and the tied LM head.

The GGUF norm weights already hold HF's `1 + w`. Layer l slides unless l % 6 == 5. Needs numpy,
gguf and tokenizers.

Two sequences are written:
- the Gemma chat prompt "What is the capital of France?";
- the first 600 tokens of TEXT_FILE (with BOS), past the sliding window.

For selected positions each output line is

    seq <TAB> pos <TAB> top-20 "id:logit" <TAB> 64 fixed "id:logit"

and the first lines (`tokens <TAB> seq <TAB> ids`) give the input ids.
"""

import sys

import gguf
import numpy as np
from tokenizers import Tokenizer


def load(path):
    r = gguf.GGUFReader(path)
    w = {}
    for t in r.tensors:
        if t.tensor_type.name not in ("F16", "F32"):
            raise SystemExit(f"{t.name}: use an F16 or F32 GGUF ({t.tensor_type.name})")
        w[t.name] = np.array(t.data, dtype=np.float64)
    return w


def rms(x, w, eps=1e-6):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def rope(x, pos, theta):
    d = x.shape[-1]
    inv = theta ** (-np.arange(0, d, 2, dtype=np.float64) / d)
    ang = pos[:, None] * inv[None, :]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def forward(w, ids, n_layers=18, n_heads=4, n_kv=1, hd=256, window=512):
    T = len(ids)
    emb = w["token_embd.weight"]
    x = emb[ids] * np.sqrt(emb.shape[1])
    pos = np.arange(T, dtype=np.float64)
    causal = np.tril(np.ones((T, T), dtype=bool))
    sliding = causal & (np.arange(T)[None, :] > np.arange(T)[:, None] - window)
    for l in range(n_layers):
        p = f"blk.{l}."
        swa = l % 6 != 5
        h = rms(x, w[p + "attn_norm.weight"])
        q = (h @ w[p + "attn_q.weight"].T).reshape(T, n_heads, hd)
        k = (h @ w[p + "attn_k.weight"].T).reshape(T, n_kv, hd)
        v = (h @ w[p + "attn_v.weight"].T).reshape(T, n_kv, hd)
        q = rms(q, w[p + "attn_q_norm.weight"])
        k = rms(k, w[p + "attn_k_norm.weight"])
        theta = 10000.0 if swa else 1000000.0
        q, k = rope(q, pos, theta), rope(k, pos, theta)
        mask = sliding if swa else causal
        out = np.zeros((T, n_heads, hd))
        for hh in range(n_heads):
            kv = hh // (n_heads // n_kv)
            sc = (q[:, hh, :] @ k[:, kv, :].T) / np.sqrt(256.0)
            sc = np.where(mask, sc, -np.inf)
            sc = np.exp(sc - sc.max(axis=1, keepdims=True))
            sc /= sc.sum(axis=1, keepdims=True)
            out[:, hh, :] = sc @ v[:, kv, :]
        o = out.reshape(T, n_heads * hd) @ w[p + "attn_output.weight"].T
        x = x + rms(o, w[p + "post_attention_norm.weight"])
        h = rms(x, w[p + "ffn_norm.weight"])
        a = gelu_tanh(h @ w[p + "ffn_gate.weight"].T) * (h @ w[p + "ffn_up.weight"].T)
        d = a @ w[p + "ffn_down.weight"].T
        x = x + rms(d, w[p + "post_ffw_norm.weight"])
    return rms(x, w["output_norm.weight"])


def main():
    gguf_path, tok_path, text_path, out_path = sys.argv[1:5]
    w = load(gguf_path)
    tok = Tokenizer.from_file(tok_path)
    chat = "<start_of_turn>user\nWhat is the capital of France?<end_of_turn>\n<start_of_turn>model\n"
    seqs = [tok.encode(chat, add_special_tokens=True).ids]
    with open(text_path, encoding="utf-8") as f:
        long_ids = tok.encode(f.read(), add_special_tokens=True).ids[:600]
    assert len(long_ids) == 600
    seqs.append(long_ids)
    positions = [list(range(len(seqs[0]))), [0, 1, 100, 300, 511, 512, 513, 540, 599]]
    rng = np.random.default_rng(0)
    fixed = sorted(int(i) for i in rng.choice(262144, size=64, replace=False))
    emb = w["token_embd.weight"]
    with open(out_path, "w") as f:
        for s, ids in enumerate(seqs):
            f.write(f"tokens\t{s}\t" + " ".join(map(str, ids)) + "\n")
        for s, ids in enumerate(seqs):
            hidden = forward(w, np.array(ids))
            for p in positions[s]:
                logits = emb @ hidden[p]
                top = np.argsort(-logits)[:20]
                f.write(f"{s}\t{p}\t" + " ".join(f"{i}:{logits[i]:.6f}" for i in top) + "\t"
                        + " ".join(f"{i}:{logits[i]:.6f}" for i in fixed) + "\n")
            print(f"sequence {s}: {len(ids)} tokens, greedy next token after the last position: "
                  f"{int(np.argmax(emb @ hidden[-1]))}")


if __name__ == "__main__":
    main()

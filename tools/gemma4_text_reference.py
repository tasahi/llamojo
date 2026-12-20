"""Reference for `tools/gemma4_text_parity.mojo`: a tiny random Gemma 4 text model whose shapes
differ from E2B, its GGUF (llama.cpp converter, placeholder vocabulary) and the HF logits.

    python tools/gemma4_text_reference.py <llama.cpp dir> <out dir> [--student] [--small [--grads]] [--softcap=<c>]

Writes <out>/tiny.gguf, ids.bin (int32 [n]) and logits.bin (float32 [n, vocab]), and for training:

- grads.safetensors: the gradient of the loss for every weight, under its GGUF name. The loss is the mean
  next-token NLL over positions 0..n-2. The tied output head contributes to `token_embd.weight`.
  Metadata `loss` holds its value. `layer_output_scale` is a constant in Gemma 4 and has no gradient.
- hidden.safetensors: `layer.<l>`, the output of every decoder layer [n, hidden].

By default the last two layers share K/V and have a double-width FFN, as in E2B. `--student` gives the
shape of Learn-Refine's student instead: 4 sliding layers per global one, 1 KV head, no sharing.

`--small` halves every width and writes only tiny.gguf, ids.bin, logits.bin and hidden.bin (float32
[layers, n, hidden]). tests/fixtures/gemma4_tiny and gemma4_tiny_student are made this way. With `--grads`
it also writes grads.safetensors and computes every reference in FP64 (stored as FP32); ggojo's fixtures of
the same names add `--grads --softcap=2`.

`--softcap=<c>` sets the final logit softcap, c * tanh(logits / c). E2B has 30; the default here is none.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

STUDENT = "--student" in sys.argv
SMALL = "--small" in sys.argv
SMALL_GRADS = SMALL and "--grads" in sys.argv
SOFTCAP = next((float(a.split("=")[1]) for a in sys.argv if a.startswith("--softcap=")), None)
llama_dir, out = [Path(a) for a in sys.argv[1:] if not a.startswith("--")]
out.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(llama_dir / "gguf-py"), str(llama_dir)]
import gguf  # noqa: E402
from conversion import get_model_class  # noqa: E402

VOCAB = 64
S, F = "sliding_attention", "full_attention"
torch.manual_seed(0)
shape = dict(
    hidden_size=128, hidden_size_per_layer_input=32, num_hidden_layers=7, layer_types=[S, S, F, S, F, S, F],
    num_kv_shared_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=32, global_head_dim=48,
    intermediate_size=192, use_double_wide_mlp=True,
)
if STUDENT:
    shape = dict(
        hidden_size=96, hidden_size_per_layer_input=16, num_hidden_layers=5, layer_types=[S, S, S, S, F],
        num_kv_shared_layers=0, num_attention_heads=4, num_key_value_heads=1, head_dim=32, global_head_dim=64,
        intermediate_size=160, use_double_wide_mlp=False,
    )
if SMALL:
    for key in ("hidden_size", "hidden_size_per_layer_input", "head_dim", "global_head_dim", "intermediate_size"):
        shape[key] //= 2
cfg = Gemma4TextConfig(
    vocab_size=VOCAB, vocab_size_per_layer_input=VOCAB, sliding_window=8, max_position_embeddings=128,
    initializer_range=0.1, tie_word_embeddings=True, final_logit_softcapping=SOFTCAP, **shape,
)
cfg._attn_implementation = "eager"
model = Gemma4ForCausalLM(cfg).eval()
with torch.no_grad():  # norms / scalars default to constants; randomise so every weight matters
    for name, p in model.named_parameters():
        if p.ndim <= 1:
            p.copy_(0.5 + torch.rand_like(p))
    if SMALL:
        for layer in model.model.layers:   # a buffer, 1 by default
            layer.layer_scalar.copy_(0.5 + torch.rand_like(layer.layer_scalar))
hf_dir = out / "hf"
model.save_pretrained(hf_dir)
# the converter counts the tokenizer entries to trim the embedding table
(hf_dir / "tokenizer.json").write_text(json.dumps(
    {"model": {"vocab": {f"t{i}": i for i in range(VOCAB)}}, "added_tokens": []}))

cls = get_model_class("Gemma4ForConditionalGeneration")


def set_vocab(self):
    toks = [f"t{i}".encode() for i in range(VOCAB)]
    self.gguf_writer.add_tokenizer_model("gemma4")
    self.gguf_writer.add_token_list(toks)
    self.gguf_writer.add_token_scores([0.0] * VOCAB)
    self.gguf_writer.add_token_types([gguf.TokenType.NORMAL] * VOCAB)


cls.set_vocab = set_vocab
cls(hf_dir, gguf.LlamaFileType.ALL_F32, out / "tiny.gguf").write()

ids = torch.randint(2, VOCAB, (1, 30))
if SMALL_GRADS:
    model.double()
with torch.no_grad():
    logits = model(ids, use_cache=False).logits[0]
ids[0].numpy().astype(np.int32).tofile(out / "ids.bin")
logits.numpy().astype(np.float32).tofile(out / "logits.bin")
print("wrote", out, "logits", tuple(logits.shape), "max|ref|", float(logits.abs().max()))

# --- Training reference: gradients under GGUF names, and layer outputs ---
TOP = {
    "embed_tokens": "token_embd", "embed_tokens_per_layer": "per_layer_token_embd", "norm": "output_norm",
    "per_layer_model_projection": "per_layer_model_proj", "per_layer_projection_norm": "per_layer_proj_norm",
}
LAYER = {
    "input_layernorm": "attn_norm", "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output", "self_attn.q_norm": "attn_q_norm",
    "self_attn.k_norm": "attn_k_norm", "post_attention_layernorm": "post_attention_norm",
    "pre_feedforward_layernorm": "ffn_norm", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down", "post_feedforward_layernorm": "post_ffw_norm", "per_layer_input_gate": "inp_gate",
    "per_layer_projection": "proj", "post_per_layer_input_norm": "post_norm",
}


def gguf_name(hf):
    parts = hf.removeprefix("model.").removesuffix(".weight").split(".")
    if parts[0] == "layers":
        return f"blk.{parts[1]}.{LAYER['.'.join(parts[2:])]}.weight"
    return TOP[parts[0]] + ".weight"


hidden = {}
for l, layer in enumerate(model.model.layers):
    layer.register_forward_hook(lambda _m, _i, o, l=l: hidden.__setitem__(
        f"layer.{l}", (o[0] if isinstance(o, tuple) else o).detach()[0].clone()))
logits = model(ids, use_cache=False).logits[0]
if SMALL:
    torch.stack([hidden[f"layer.{l}"] for l in range(len(hidden))]).numpy().astype(np.float32).tofile(out / "hidden.bin")
    shutil.rmtree(hf_dir)
    if not SMALL_GRADS:
        sys.exit()
loss = torch.nn.functional.cross_entropy(logits[:-1], ids[0, 1:])
loss.backward()

stored = {t.name: t for t in gguf.GGUFReader(out / "tiny.gguf").tensors}
grads = {}
for name, p in model.named_parameters():
    g = gguf_name(name)
    # The GGUF must hold exactly the weights these gradients belong to
    if not np.array_equal(np.asarray(stored[g].data).reshape(-1), p.detach().float().numpy().reshape(-1)):
        raise SystemExit(f"{name}: {g} in the GGUF has other values")
    if p.grad is None or float(p.grad.abs().max()) == 0.0:
        raise SystemExit(f"{name}: no gradient")
    grads[g] = p.grad.float().contiguous()
left = [n for n in stored if n not in grads and n != "rope_freqs.weight" and "layer_output_scale" not in n]
if left:
    raise SystemExit(f"GGUF tensors without a gradient: {left}")
save_file(grads, out / "grads.safetensors", metadata={"loss": repr(loss.item())})
if not SMALL:
    save_file(hidden, out / "hidden.safetensors")
print(f"loss {loss.item():.6f}, {len(grads)} gradients, {len(hidden)} layer outputs")

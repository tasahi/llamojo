"""Reference for `tools/gemma4_text_parity.mojo`: a tiny random Gemma 4 text model whose shapes
differ from E2B, its GGUF (llama.cpp converter, placeholder vocabulary) and the HF logits.

    python tools/gemma4_text_reference.py <llama.cpp dir> <out dir>

Writes <out>/tiny.gguf, ids.bin (int32 [n]) and logits.bin (float32 [n, vocab]).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

llama_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path[:0] = [str(llama_dir / "gguf-py"), str(llama_dir)]
import gguf  # noqa: E402
from conversion import get_model_class  # noqa: E402

VOCAB = 64
S, F = "sliding_attention", "full_attention"
torch.manual_seed(0)
cfg = Gemma4TextConfig(
    vocab_size=VOCAB, vocab_size_per_layer_input=VOCAB, hidden_size=128, hidden_size_per_layer_input=32,
    num_hidden_layers=7, layer_types=[S, S, F, S, F, S, F], num_kv_shared_layers=2,
    num_attention_heads=4, num_key_value_heads=2, head_dim=32, global_head_dim=48,
    intermediate_size=192, use_double_wide_mlp=True, sliding_window=8, max_position_embeddings=128,
    initializer_range=0.1, tie_word_embeddings=True,
)
cfg._attn_implementation = "eager"
model = Gemma4ForCausalLM(cfg).eval()
with torch.no_grad():  # norms / scalars default to constants; randomise so every weight matters
    for name, p in model.named_parameters():
        if p.ndim <= 1:
            p.copy_(0.5 + torch.rand_like(p))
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
with torch.no_grad():
    logits = model(ids, use_cache=False).logits[0]
ids[0].numpy().astype(np.int32).tofile(out / "ids.bin")
logits.numpy().astype(np.float32).tofile(out / "logits.bin")
print("wrote", out, "logits", tuple(logits.shape), "max|ref|", float(logits.abs().max()))

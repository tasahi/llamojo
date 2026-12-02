"""llama.cpp reference for `tools/mistral3_parity.mojo`.

    python tools/mistral3_reference.py model <model.gguf> <out dir>
    python tools/mistral3_reference.py tiny <llama.cpp dir> <out dir> [--no-temp]

`model` evaluates a short prompt on a real GGUF. `tiny` first writes a random F32 Mistral3 GGUF
whose YaRN original context is 8 positions, so `attention.temperature_scale` takes effect within
30 tokens (`--no-temp` omits the key). Both write <out>/ids.bin (int32 [n]) and
<out>/logits.bin (float32 [n, vocab]).
"""
import sys
from pathlib import Path

import numpy as np
from llama_cpp import Llama

PROMPT = "[INST] Explain in two sentences why the sky is blue and sunsets are red. [/INST]"


def write_tiny(llama_dir: Path, path: Path, with_temp: bool):
    sys.path.insert(0, str(llama_dir / "gguf-py"))
    import gguf

    vocab, dim, ff, heads, kv_heads, head_dim, layers = 64, 64, 128, 4, 2, 16, 2
    rng = np.random.default_rng(0)

    def rand(*shape):
        return (rng.standard_normal(shape) * 0.15).astype(np.float32)

    w = gguf.GGUFWriter(str(path), "mistral3")
    w.add_context_length(128)
    w.add_embedding_length(dim)
    w.add_block_count(layers)
    w.add_feed_forward_length(ff)
    w.add_head_count(heads)
    w.add_head_count_kv(kv_heads)
    w.add_key_length(head_dim)
    w.add_value_length(head_dim)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_vocab_size(vocab)
    w.add_rope_dimension_count(head_dim)
    w.add_rope_freq_base(10000.0)
    w.add_rope_scaling_type(gguf.RopeScalingType.YARN)
    w.add_rope_scaling_factor(4.0)
    w.add_rope_scaling_orig_ctx_len(8)
    w.add_rope_scaling_yarn_beta_fast(32.0)
    w.add_rope_scaling_yarn_beta_slow(1.0)
    if with_temp:
        w.add_attn_temperature_scale(0.5)
    w.add_tokenizer_model("llama")
    w.add_token_list([f"t{i}".encode() for i in range(vocab)])
    w.add_token_scores([0.0] * vocab)
    w.add_token_types([gguf.TokenType.NORMAL] * vocab)

    w.add_tensor("token_embd.weight", rand(vocab, dim))
    w.add_tensor("output_norm.weight", np.ones(dim, np.float32))
    for i in range(layers):
        p = f"blk.{i}."
        w.add_tensor(p + "attn_norm.weight", np.ones(dim, np.float32))
        w.add_tensor(p + "attn_q.weight", rand(heads * head_dim, dim))
        w.add_tensor(p + "attn_k.weight", rand(kv_heads * head_dim, dim))
        w.add_tensor(p + "attn_v.weight", rand(kv_heads * head_dim, dim))
        w.add_tensor(p + "attn_output.weight", rand(dim, heads * head_dim))
        w.add_tensor(p + "ffn_norm.weight", np.ones(dim, np.float32))
        w.add_tensor(p + "ffn_gate.weight", rand(ff, dim))
        w.add_tensor(p + "ffn_up.weight", rand(ff, dim))
        w.add_tensor(p + "ffn_down.weight", rand(dim, ff))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def main():
    mode, source, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    if mode == "tiny":
        model_path = out / "tiny.gguf"
        write_tiny(source, model_path, "--no-temp" not in sys.argv)
    else:
        model_path = source
    llm = Llama(str(model_path), n_ctx=64, n_batch=64, n_threads=2, logits_all=True, verbose=False)
    if mode == "tiny":
        ids = [int(i) for i in np.random.default_rng(1).integers(3, 64, 30)]
    else:
        ids = llm.tokenize(PROMPT.encode(), add_bos=True, special=True)
    llm.eval(ids)
    np.asarray(ids, np.int32).tofile(out / "ids.bin")
    np.asarray(llm.scores[: len(ids)], np.float32).tofile(out / "logits.bin")
    print("tokens", len(ids), "vocab", llm.n_vocab())


if __name__ == "__main__":
    main()

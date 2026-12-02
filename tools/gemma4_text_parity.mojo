""" Gemma 4 text decoder parity against Hugging Face transformers.

    python tools/gemma4_text_reference.py <llama.cpp dir> <ref dir>
    mojo run -I src -I vendor/llama2.mojo -I vendor/MojoLlama/src tools/gemma4_text_parity.mojo <ref dir>
"""

from std.sys import argv
from std.math import abs
from llamojo.llama import (
    llama_backend_init, llama_model_default_params, llama_model_load_from_file, llama_model_free,
    llama_context_default_params, llama_init_from_model, llama_free, llama_batch_init, llama_batch_free,
    llama_decode, llama_get_logits_ith,
)


def _read(path: String) raises -> List[UInt8]:
    with open(path, "r") as f:
        return f.read_bytes()


def main() raises:
    var ref_dir = String(argv()[1])
    var ib = _read(ref_dir + "/ids.bin")
    var lb = _read(ref_dir + "/logits.bin")
    var ids = ib.unsafe_ptr().unsafe_bitcast[Int32]()
    var want = lb.unsafe_ptr().unsafe_bitcast[Float32]()
    var n = len(ib) // 4

    llama_backend_init()
    var model = llama_model_load_from_file(ref_dir + "/tiny.gguf", llama_model_default_params())
    if Int(model) == 0:
        raise Error("could not load the tiny model")
    var vocab = model[].config.vocab_size
    var params = llama_context_default_params()
    params.n_ctx = 64
    params.n_batch = 64
    params.n_threads = 2
    var ctx = llama_init_from_model(model, params)
    var batch = llama_batch_init(Int32(n), embd=0, n_seq_max=1)
    for i in range(n):
        batch.token[unsafe_offset=i] = ids[unsafe_offset=i]
        batch.pos[unsafe_offset=i] = Int32(i)
        batch.logits[unsafe_offset=i] = 1
    if llama_decode(ctx, batch) != 0:
        raise Error("llama_decode failed")

    var worst: Float32 = 0.0
    var max_ref: Float32 = 0.0
    var first_bad = -1
    for i in range(n):
        var got = llama_get_logits_ith(ctx, Int32(i))
        for v in range(vocab):
            var w = want[unsafe_offset=i * vocab + v]
            var d = abs(got[unsafe_offset=v] - w)
            worst = max(worst, d)
            max_ref = max(max_ref, abs(w))
            if d > 1e-2 and first_bad < 0:
                first_bad = i
    _ = ib^
    _ = lb^
    print("tokens", n, "vocab", vocab, ": max|diff| =", worst, " max|ref| =", max_ref)
    llama_batch_free(batch)
    llama_free(ctx)
    llama_model_free(model)
    if first_bad >= 0:
        raise Error("GEMMA 4 TEXT DIFFERS FROM HF, first at position " + String(first_bad))
    print("GEMMA 4 TEXT MATCHES HF ✓")

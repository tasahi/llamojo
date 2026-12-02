""" Prompt prefill and single-token decode timing for dense GGUF models.

    mistral3_prefill_bench <model.gguf> [prompt tokens: 32] [repeats: 3] [threads: 2]

One untimed warm-up pass pages the weights in. Only the last prompt token requests logits.
"""

from std.sys import argv
from std.time import perf_counter_ns
from llamojo.llama import (
    llama_backend_init, llama_model_default_params, llama_model_load_from_file, llama_model_free,
    llama_context_default_params, llama_init_from_model, llama_free, llama_batch_init, llama_batch_free,
    llama_decode,
)


def main() raises:
    var path = String(argv()[1])
    var n = Int(String(argv()[2])) if len(argv()) > 2 else 32
    var repeats = Int(String(argv()[3])) if len(argv()) > 3 else 3
    var threads = Int(String(argv()[4])) if len(argv()) > 4 else 2

    llama_backend_init()
    var model = llama_model_load_from_file(path, llama_model_default_params())
    if Int(model) == 0:
        raise Error("could not load " + path)
    var params = llama_context_default_params()
    params.n_ctx = UInt32(n + 8)
    params.n_batch = UInt32(n)
    params.n_threads = Int32(threads)
    var ctx = llama_init_from_model(model, params)
    var batch = llama_batch_init(Int32(n), embd=0, n_seq_max=1)

    for rep in range(repeats + 1):
        batch.n_tokens = Int32(n)
        for i in range(n):
            batch.token[unsafe_offset=i] = Int32(1000 + (i * 37) % 5000)
            batch.pos[unsafe_offset=i] = Int32(i)
            batch.logits[unsafe_offset=i] = 1 if i == n - 1 else 0
        var t0 = perf_counter_ns()
        if llama_decode(ctx, batch) != 0:
            raise Error("llama_decode failed")
        var prefill = Float64(perf_counter_ns() - t0) / 1e9

        batch.n_tokens = 1
        batch.token[unsafe_offset=0] = 1000
        batch.pos[unsafe_offset=0] = Int32(n)
        batch.logits[unsafe_offset=0] = 1
        t0 = perf_counter_ns()
        if llama_decode(ctx, batch) != 0:
            raise Error("llama_decode failed")
        var single = Float64(perf_counter_ns() - t0) / 1e9
        var label = String("warm-up") if rep == 0 else "run " + String(rep)
        print(label, ": prefill", n, "tokens", prefill, "s =", Float64(n) / prefill,
              "tok/s ; single token", single, "s", flush=True)

    llama_batch_free(batch)
    llama_free(ctx)
    llama_model_free(model)

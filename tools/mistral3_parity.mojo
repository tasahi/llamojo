""" Mistral3 / Ministral 3 logit parity against llama.cpp.

    python tools/mistral3_reference.py model <model.gguf> <ref dir>
    mistral3_parity <model.gguf> <ref dir> [batch size, default: whole prompt]

Prints per-run logit differences, top-1 agreement and the decode time.
"""

from std.sys import argv
from std.math import abs, sqrt
from std.time import perf_counter_ns
from llamojo.llama import (
    llama_backend_init, llama_model_default_params, llama_model_load_from_file, llama_model_free,
    llama_context_default_params, llama_init_from_model, llama_free, llama_batch_init, llama_batch_free,
    llama_decode, llama_get_logits_ith,
)


def _read(path: String) raises -> List[UInt8]:
    with open(path, "r") as f:
        return f.read_bytes()


def main() raises:
    var model_path = String(argv()[1])
    var ref_dir = String(argv()[2])
    var ib = _read(ref_dir + "/ids.bin")
    var lb = _read(ref_dir + "/logits.bin")
    var ids = ib.unsafe_ptr().unsafe_bitcast[Int32]()
    var want = lb.unsafe_ptr().unsafe_bitcast[Float32]()
    var n = len(ib) // 4
    var chunk = Int(String(argv()[3])) if len(argv()) > 3 else n

    llama_backend_init()
    var model = llama_model_load_from_file(model_path, llama_model_default_params())
    if Int(model) == 0:
        raise Error("could not load " + model_path)
    var vocab = model[].config.vocab_size
    var params = llama_context_default_params()
    params.n_ctx = 64
    params.n_batch = UInt32(chunk)
    params.n_threads = 2
    var ctx = llama_init_from_model(model, params)
    var batch = llama_batch_init(Int32(chunk), embd=0, n_seq_max=1)

    var worst: Float32 = 0.0
    var sum_sq: Float64 = 0.0
    var agree = 0
    var decode_ns = 0
    var start = 0
    while start < n:
        var m = min(chunk, n - start)
        batch.n_tokens = Int32(m)
        for i in range(m):
            batch.token[unsafe_offset=i] = ids[unsafe_offset=start + i]
            batch.pos[unsafe_offset=i] = Int32(start + i)
            batch.logits[unsafe_offset=i] = 1
        var t0 = perf_counter_ns()
        if llama_decode(ctx, batch) != 0:
            raise Error("llama_decode failed")
        decode_ns += Int(perf_counter_ns() - t0)
        for i in range(m):
            var got = llama_get_logits_ith(ctx, Int32(i))
            var row = (start + i) * vocab
            var best_got = 0
            var best_want = 0
            for v in range(vocab):
                var w = want[unsafe_offset=row + v]
                var d = abs(got[unsafe_offset=v] - w)
                worst = max(worst, d)
                sum_sq += Float64(d) * Float64(d)
                if got[unsafe_offset=v] > got[unsafe_offset=best_got]:
                    best_got = v
                if w > want[unsafe_offset=row + best_want]:
                    best_want = v
            if best_got == best_want:
                agree += 1
            else:
                print("  position", start + i, ": top-1", best_got, "expected", best_want)
        start += m

    print("tokens", n, "batch", chunk, ": max|diff| =", worst,
          " rms =", sqrt(sum_sq / Float64(n * vocab)),
          " top-1", agree, "/", n, " decode", decode_ns // 1000000, "ms (includes a logit row per token)")
    _ = ib^
    _ = lb^
    llama_batch_free(batch)
    llama_free(ctx)
    llama_model_free(model)

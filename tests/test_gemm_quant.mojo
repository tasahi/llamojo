""" Differential test: batched quantized kernels vs the single-vector Q4_K / Q6_K kernels."""

from std.math import abs
from std.memory.alloc import unsafe_alloc

from llamojo.types import GGMLType, ggml_type_size, ggml_block_size
from llamojo.backend.kernels_quant import quantize_row_q8_k, dot_q4_k_q8_k_row, dot_q6_k_q8_k_row
from llamojo.backend.kernels_gemm_quant import gemm_quant_rows


def _check(dtype: UInt32, name: String) raises:
    var nc = 768
    var rows = 5
    var n_vec = 7  # one tile of 4 plus 3 single vectors
    var bpr = (nc // Int(ggml_block_size(dtype))) * Int(ggml_type_size(dtype))
    var q8_stride = (nc // 256) * 292
    var w = unsafe_alloc[UInt8](rows * bpr)
    var x = unsafe_alloc[Float32](n_vec * nc)
    var q8 = unsafe_alloc[UInt8](n_vec * q8_stride)
    var got = unsafe_alloc[Float32](n_vec * rows)

    var state: UInt32 = 12345
    for i in range(rows * bpr):
        state = state * 1103515245 + 12345
        w[unsafe_offset=i] = UInt8((state >> 16) & 0xFF)
    # give every block finite half-precision scales (random bytes could encode inf / nan)
    for r in range(rows):
        for b in range(nc // 256):
            var base = r * bpr + b * (bpr // (nc // 256))
            var at = base if dtype == GGMLType.Q4_K else base + 208
            w[unsafe_offset=at] = 0x00
            w[unsafe_offset=at + 1] = 0x21  # about 0.0098
            if dtype == GGMLType.Q4_K:
                w[unsafe_offset=at + 2] = 0x00
                w[unsafe_offset=at + 3] = 0x25
    for i in range(n_vec * nc):
        state = state * 1103515245 + 12345
        x[unsafe_offset=i] = Float32(Int((state >> 16) % 2001) - 1000) * 0.003
    for t in range(n_vec):
        quantize_row_q8_k(x.unsafe_offset(t * nc), q8.unsafe_offset(t * q8_stride), nc)

    var worst: Float32 = 0.0
    var largest: Float32 = 0.0
    for add in range(2):
        for i in range(n_vec * rows):
            got[unsafe_offset=i] = 1.5
        gemm_quant_rows(dtype, w, 0, rows, nc, x, nc, q8, q8_stride, n_vec, got, rows, add=add == 1)
        for t in range(n_vec):
            for r in range(rows):
                var w_row = w.unsafe_offset(r * bpr)
                var qv = q8.unsafe_offset(t * q8_stride)
                var want = dot_q4_k_q8_k_row(w_row, qv, nc) if dtype == GGMLType.Q4_K else dot_q6_k_q8_k_row(w_row, qv, nc)
                if add == 1:
                    want += 1.5
                worst = max(worst, abs(got[unsafe_offset=t * rows + r] - want) / max(Float32(1.0), abs(want)))
                largest = max(largest, abs(want))
    print(name, ": max relative diff", worst, " max |value|", largest)
    if not (worst < 1e-4) or largest < 1.0:
        raise Error(name + " batched kernel differs from the single-vector kernel")
    w.unsafe_free()
    x.unsafe_free()
    q8.unsafe_free()
    got.unsafe_free()


def main() raises:
    _check(GGMLType.Q4_K, "Q4_K")
    _check(GGMLType.Q6_K, "Q6_K")
    print("batched quantized kernels match ✓")

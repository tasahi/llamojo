""" Differential test: batched kernels vs the single-vector kernels and `dequantize_row`."""

from std.math import abs
from std.memory.alloc import unsafe_alloc

from llamojo.types import GGMLType, ggml_type_size, ggml_block_size
from llamojo.backend.kernels_quant import (
    quantize_row_q8_k, dot_q4_k_q8_k_row, dot_q6_k_q8_k_row, dot_f32_row, dot_quant_row, dequantize_row,
)
from llamojo.backend.kernels_gemm_quant import gemm_quant_rows, unpack_row_f32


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


def _check_float(dtype: UInt32, name: String, nc: Int) raises:
    """ Float formats: bit-identical to `dot_f32_row` on the dequantized row for every batch size."""
    var rows = 8  # two tiles of 3 rows plus 2 single rows
    var max_vec = 9
    var block = Int(ggml_block_size(dtype))
    var type_size = Int(ggml_type_size(dtype))
    var bpr = nc // block * type_size
    var w = unsafe_alloc[UInt8](rows * bpr)
    var x = unsafe_alloc[Float32](max_vec * nc)
    var row = unsafe_alloc[Float32](nc)
    var unpacked = unsafe_alloc[Float32](nc)
    var got = unsafe_alloc[Float32](max_vec * rows)
    var no_q8 = unsafe_alloc[UInt8](1)

    var state: UInt32 = 999
    for i in range(rows * bpr):
        state = state * 1103515245 + 12345
        w[unsafe_offset=i] = UInt8((state >> 16) & 0xFF)
    if block == 1:  # finite values: F32 / F16 / BF16 with a small exponent
        for i in range(rows * nc):
            if dtype == GGMLType.F32:
                w.unsafe_bitcast[Float32]()[unsafe_offset=i] = Float32((i * 7919) % 2003 - 1001) * 0.0007
            else:
                var hi = w[unsafe_offset=2 * i + 1]
                w[unsafe_offset=2 * i + 1] = (hi & 0x83) | 0x34 if dtype == GGMLType.F16 else (hi & 0x80) | 0x3D
    else:
        for b in range(rows * bpr // type_size):
            w[unsafe_offset=b * type_size] = UInt8(b % 251)
            w[unsafe_offset=b * type_size + 1] = 0x21
            if dtype == GGMLType.Q4_1:
                w[unsafe_offset=b * type_size + 3] = 0xA1
    for i in range(max_vec * nc):
        state = state * 1103515245 + 12345
        x[unsafe_offset=i] = Float32(Int((state >> 16) % 2001) - 1000) * 0.003

    var largest: Float32 = 0.0
    for n_vec in range(1, max_vec + 1):
        for add in range(2):
            for i in range(max_vec * rows):
                got[unsafe_offset=i] = 1.5
            gemm_quant_rows(dtype, w, 1, rows, nc, x, nc, no_q8, 0, n_vec, got, rows, add=add == 1)
            for r in range(rows):
                var w_row = w.unsafe_offset(r * bpr)
                dequantize_row(dtype, w_row, row, nc)
                unpack_row_f32(dtype, w_row, unpacked, nc)
                for j in range(nc):
                    if row[unsafe_offset=j] != unpacked[unsafe_offset=j]:
                        raise Error(name + " unpack_row_f32 differs from dequantize_row")
                for t in range(max_vec):
                    var xt = x.unsafe_offset(t * nc)
                    var want = dot_f32_row(row, xt, nc)
                    if abs(want - dot_quant_row(dtype, w_row, xt, nc)) > 1e-3:
                        raise Error(name + " differs from dot_quant_row")
                    largest = max(largest, abs(want))
                    if add == 1:
                        want += 1.5
                    if r == 0 or t >= n_vec:
                        want = 1.5  # outside the requested rows / activations
                    if got[unsafe_offset=t * rows + r] != want:
                        raise Error(name + " batched kernel is not bit-identical to dot_f32_row")
    if largest < 0.5:
        raise Error(name + " test data is degenerate")
    print(name, "nc", nc, ": identical for 1 to", max_vec, "vectors, max |value|", largest)
    w.unsafe_free()
    x.unsafe_free()
    row.unsafe_free()
    unpacked.unsafe_free()
    got.unsafe_free()
    no_q8.unsafe_free()


def main() raises:
    _check(GGMLType.Q4_K, "Q4_K")
    _check(GGMLType.Q6_K, "Q6_K")
    _check_float(GGMLType.F32, "F32", 576)
    _check_float(GGMLType.F32, "F32", 77)  # not a multiple of the SIMD width
    _check_float(GGMLType.F16, "F16", 77)
    _check_float(GGMLType.BF16, "BF16", 77)
    _check_float(GGMLType.Q8_0, "Q8_0", 576)
    _check_float(GGMLType.Q5_0, "Q5_0", 576)
    _check_float(GGMLType.Q4_0, "Q4_0", 576)
    _check_float(GGMLType.Q4_1, "Q4_1", 576)
    print("batched quantized kernels match ✓")

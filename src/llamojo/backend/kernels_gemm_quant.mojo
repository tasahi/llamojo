""" Weight-row x multi-token kernels for batched prefill and batched multi-sequence decoding.

One Q4_K / Q6_K weight row is unpacked once per tile of `NV` Q8_K activation vectors, and each
weight row is reused across the whole token batch while it is still in L1. Integer sums are
accumulated exactly, so results match the single-vector `dot_q4_k_q8_k_row` /
`dot_q6_k_q8_k_row` kernels up to float summation order.

The float formats (FP32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0) are unpacked to FP32 rows once per batch and
multiplied in tiles of `_F_ROWS` rows x `_F_TILE` activations. Every (row, activation) pair is
summed exactly as in `dot_f32_row`, whatever tile it lands in, so a token's result does not depend
on how many tokens share its batch.
"""

from std.memory import Pointer, bitcast
from std.memory.alloc import unsafe_alloc
from std.ffi import external_call
from std.collections import Array

from .isa import load_f16_scale, F32xW, SIMD_WIDTH
from .kernels_quant import BytePtr, FloatPtr, k4_scale, dot_quant_row, dequantize_row
from ..types import GGMLType, ggml_type_size, ggml_block_size

comptime _I32x8 = SIMD[DType.int32, 8]
comptime _TILE = 4
comptime _F_ROWS = 3  # 3 rows x 4 activations = 12 accumulators, which fit the 16 AVX2 registers
comptime _F_TILE = 4


@always_inline
def _madd(u: SIMD[DType.uint8, 32], y: SIMD[DType.int8, 32]) -> _I32x8:
    """ Sum of u[i] * y[i] over groups of four lanes (AVX2 pmaddubsw + pmaddwd)."""
    var p16 = external_call["llvm.x86.avx2.pmadd.ub.sw", SIMD[DType.int16, 16]](u, y)
    return external_call["llvm.x86.avx2.pmadd.wd", _I32x8](p16, SIMD[DType.int16, 16](1))


@always_inline
def _q4k_row_tile[NV: Int](
    w: BytePtr, q8: BytePtr, q8_stride: Int, nc: Int, out_ptr: FloatPtr, out_stride: Int, add: Bool,
):
    """ out[v * out_stride] (+)= dot(Q4_K row `w`, Q8_K vector v) for v in [0, NV)."""
    var total = Array[Float32, NV](fill=0.0)
    for blk in range(nc // 256):
        var bo = blk * 144
        var yo = blk * 292
        var d_w = load_f16_scale(w, bo)
        var dm_w = load_f16_scale(w, bo + 2)
        var scales_ptr = w.unsafe_offset(bo + 4)
        var acc = Array[_I32x8, NV](fill=_I32x8(0))
        var acc_min = Array[Int32, NV](fill=0)

        for seg in range(4):  # 64 weights each
            var b = w.unsafe_offset(bo + 16 + seg * 32).unsafe_load[width=32]()
            var lo = b & UInt8(0x0F)
            var hi = b >> UInt8(4)
            var sc1: UInt8 = 0
            var sc2: UInt8 = 0
            var m1: UInt8 = 0
            var m2: UInt8 = 0
            k4_scale(seg * 2, scales_ptr, sc1, m1)
            k4_scale(seg * 2 + 1, scales_ptr, sc2, m2)
            var s1 = _I32x8(Int32(sc1))
            var s2 = _I32x8(Int32(sc2))
            comptime for v in range(NV):
                var y = q8.unsafe_offset(v * q8_stride + yo + 4)
                var y1 = y.unsafe_offset(seg * 64).unsafe_load[width=32]().cast[DType.int8]()
                var y2 = y.unsafe_offset(seg * 64 + 32).unsafe_load[width=32]().cast[DType.int8]()
                acc[v] += _madd(lo, y1) * s1 + _madd(hi, y2) * s2
                var bsums = y.unsafe_offset(256).unsafe_bitcast[Int16]()
                var g = seg * 4
                acc_min[v] += Int32(m1) * (Int32(bsums[unsafe_offset=g]) + Int32(bsums[unsafe_offset=g + 1]))
                acc_min[v] += Int32(m2) * (Int32(bsums[unsafe_offset=g + 2]) + Int32(bsums[unsafe_offset=g + 3]))

        comptime for v in range(NV):
            var d_y = q8.unsafe_offset(v * q8_stride + yo).unsafe_bitcast[Float32]()[unsafe_offset=0]
            total[v] += d_y * (d_w * Float32(acc[v].reduce_add()) - dm_w * Float32(acc_min[v]))

    comptime for v in range(NV):
        var o = out_ptr.unsafe_offset(v * out_stride)
        o[unsafe_offset=0] = (o[unsafe_offset=0] + total[v]) if add else total[v]


@always_inline
def _q6k_row_tile[NV: Int](
    w: BytePtr, q8: BytePtr, q8_stride: Int, nc: Int, out_ptr: FloatPtr, out_stride: Int, add: Bool,
):
    """ out[v * out_stride] (+)= dot(Q6_K row `w`, Q8_K vector v) for v in [0, NV)."""
    var total = Array[Float32, NV](fill=0.0)
    for blk in range(nc // 256):
        var bo = blk * 210
        var yo = blk * 292
        var d_w = load_f16_scale(w, bo + 208)
        var acc = Array[_I32x8, NV](fill=_I32x8(0))
        var acc_off = Array[Int32, NV](fill=0)

        for half in range(2):  # 128 weights each
            var ql = w.unsafe_offset(bo + half * 64)
            var qh = w.unsafe_offset(bo + 128 + half * 32)
            var sc = w.unsafe_offset(bo + 192 + half * 8)
            for g in range(2):  # 32 lanes of each of the four interleaved streams
                var low_a = ql.unsafe_offset(g * 16).unsafe_load[width=16]()
                var low_b = ql.unsafe_offset(g * 16 + 32).unsafe_load[width=16]()
                var high = qh.unsafe_offset(g * 16).unsafe_load[width=16]()
                var u0 = (low_a & UInt8(0x0F)) | ((high & UInt8(3)) << UInt8(4))
                var u1 = (low_b & UInt8(0x0F)) | (((high >> UInt8(2)) & UInt8(3)) << UInt8(4))
                var u2 = (low_a >> UInt8(4)) | (((high >> UInt8(4)) & UInt8(3)) << UInt8(4))
                var u3 = (low_b >> UInt8(4)) | (((high >> UInt8(6)) & UInt8(3)) << UInt8(4))
                # lanes of u0..u3 pair with y offsets half*128 + g*16 + {0, 32, 64, 96}
                var u01 = u0.join(u1)
                var u23 = u2.join(u3)
                var s0 = Int32(bitcast[DType.int8](sc[unsafe_offset=g]))
                var s1 = Int32(bitcast[DType.int8](sc[unsafe_offset=g + 2]))
                var s2 = Int32(bitcast[DType.int8](sc[unsafe_offset=g + 4]))
                var s3 = Int32(bitcast[DType.int8](sc[unsafe_offset=g + 6]))
                var s01 = SIMD[DType.int32, 4](s0).join(SIMD[DType.int32, 4](s1))
                var s23 = SIMD[DType.int32, 4](s2).join(SIMD[DType.int32, 4](s3))
                var at = half * 128 + g * 16
                comptime for v in range(NV):
                    var y = q8.unsafe_offset(v * q8_stride + yo + 4)
                    var y01 = y.unsafe_offset(at).unsafe_load[width=16]().join(
                        y.unsafe_offset(at + 32).unsafe_load[width=16]()).cast[DType.int8]()
                    var y23 = y.unsafe_offset(at + 64).unsafe_load[width=16]().join(
                        y.unsafe_offset(at + 96).unsafe_load[width=16]()).cast[DType.int8]()
                    acc[v] += _madd(u01, y01) * s01 + _madd(u23, y23) * s23
                    var bsums = y.unsafe_offset(256).unsafe_bitcast[Int16]()
                    var gi = at // 16
                    acc_off[v] += s0 * Int32(bsums[unsafe_offset=gi]) + s1 * Int32(bsums[unsafe_offset=gi + 2])
                    acc_off[v] += s2 * Int32(bsums[unsafe_offset=gi + 4]) + s3 * Int32(bsums[unsafe_offset=gi + 6])

        comptime for v in range(NV):
            var d_y = q8.unsafe_offset(v * q8_stride + yo).unsafe_bitcast[Float32]()[unsafe_offset=0]
            total[v] += Float32(acc[v].reduce_add() - Int32(32) * acc_off[v]) * (d_w * d_y)

    comptime for v in range(NV):
        var o = out_ptr.unsafe_offset(v * out_stride)
        o[unsafe_offset=0] = (o[unsafe_offset=0] + total[v]) if add else total[v]


@always_inline
def _is_float_tiled(dtype: UInt32) -> Bool:
    """ True for the formats handled by unpacking rows to FP32."""
    return (
        dtype == GGMLType.F32 or dtype == GGMLType.F16 or dtype == GGMLType.BF16 or dtype == GGMLType.Q8_0
        or dtype == GGMLType.Q4_0 or dtype == GGMLType.Q4_1 or dtype == GGMLType.Q5_0
    )


def unpack_row_f32(dtype: UInt32, w: BytePtr, dst: FloatPtr, nc: Int):
    """ `dequantize_row` with SIMD paths for Q8_0, Q5_0 and F16 (identical output)."""
    if dtype == GGMLType.Q8_0:
        for blk in range(nc // 32):
            var d = SIMD[DType.float32, 32](load_f16_scale(w, blk * 34))
            var q = w.unsafe_offset(blk * 34 + 2).unsafe_bitcast[Int8]().unsafe_load[width=32]()
            dst.unsafe_store[width=32](blk * 32, q.cast[DType.float32]() * d)
    elif dtype == GGMLType.Q5_0:
        var shifts = SIMD[DType.uint32, 16](0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
        for blk in range(nc // 32):
            var b = w.unsafe_offset(blk * 22)
            var d = SIMD[DType.float32, 16](load_f16_scale(b, 0))
            var h_lo = SIMD[DType.uint32, 16](UInt32(b[unsafe_offset=2]) | (UInt32(b[unsafe_offset=3]) << 8))
            var h_hi = SIMD[DType.uint32, 16](UInt32(b[unsafe_offset=4]) | (UInt32(b[unsafe_offset=5]) << 8))
            var p = b.unsafe_offset(6).unsafe_load[width=16]()
            var lo = (p & UInt8(0x0F)).cast[DType.uint32]() | (((h_lo >> shifts) & UInt32(1)) << UInt32(4))
            var hi = (p >> UInt8(4)).cast[DType.uint32]() | (((h_hi >> shifts) & UInt32(1)) << UInt32(4))
            dst.unsafe_store[width=16](blk * 32, (lo.cast[DType.int32]() - Int32(16)).cast[DType.float32]() * d)
            dst.unsafe_store[width=16](blk * 32 + 16, (hi.cast[DType.int32]() - Int32(16)).cast[DType.float32]() * d)
    elif dtype == GGMLType.F16:
        var src = w.unsafe_bitcast[Float16]()
        var i = 0
        while i + SIMD_WIDTH <= nc:
            dst.unsafe_store[width=SIMD_WIDTH](i, src.unsafe_load[width=SIMD_WIDTH](i).cast[DType.float32]())
            i += SIMD_WIDTH
        while i < nc:
            dst[unsafe_offset=i] = Float32(src[unsafe_offset=i])
            i += 1
    else:
        dequantize_row(dtype, w, dst, nc)


@always_inline
def _f32_tile[NR: Int, NV: Int](
    w: FloatPtr, w_stride: Int, x: FloatPtr, x_stride: Int, nc: Int, out_ptr: FloatPtr, out_stride: Int, add: Bool,
):
    """ out[v * out_stride + r] (+)= dot(FP32 row r, activation v) for r in [0, NR), v in [0, NV)."""
    var acc = Array[F32xW, NR * NV](fill=F32xW(0.0))
    var i = 0
    while i + SIMD_WIDTH <= nc:
        comptime for v in range(NV):
            var xv = x.unsafe_load[width=SIMD_WIDTH](v * x_stride + i)
            comptime for r in range(NR):
                acc[r * NV + v] += w.unsafe_load[width=SIMD_WIDTH](r * w_stride + i) * xv
        i += SIMD_WIDTH
    comptime for v in range(NV):
        comptime for r in range(NR):
            var total = acc[r * NV + v].reduce_add()
            for j in range(i, nc):
                total += w[unsafe_offset=r * w_stride + j] * x[unsafe_offset=v * x_stride + j]
            var o = out_ptr.unsafe_offset(v * out_stride + r)
            o[unsafe_offset=0] = (o[unsafe_offset=0] + total) if add else total


@always_inline
def _f32_rows[NR: Int](
    w: FloatPtr, w_stride: Int, x: FloatPtr, x_stride: Int, nc: Int, n_vec: Int,
    out_ptr: FloatPtr, out_stride: Int, add: Bool,
):
    """ Multiply `NR` FP32 rows with all `n_vec` activations."""
    var t = 0
    while t + _F_TILE <= n_vec:
        _f32_tile[NR, _F_TILE](w, w_stride, x.unsafe_offset(t * x_stride), x_stride, nc,
                               out_ptr.unsafe_offset(t * out_stride), out_stride, add)
        t += _F_TILE
    while t < n_vec:
        _f32_tile[NR, 1](w, w_stride, x.unsafe_offset(t * x_stride), x_stride, nc,
                         out_ptr.unsafe_offset(t * out_stride), out_stride, add)
        t += 1


def _gemm_float_rows(
    dtype: UInt32, w: BytePtr, row_start: Int, row_end: Int, nc: Int, bpr: Int,
    x: FloatPtr, x_stride: Int, n_vec: Int, out_ptr: FloatPtr, out_stride: Int, add: Bool,
):
    """ `gemm_quant_rows` for the formats accepted by `_is_float_tiled`."""
    var is_f32 = dtype == GGMLType.F32
    var scratch = unsafe_alloc[Float32](1 if is_f32 else _F_ROWS * nc)
    var r = row_start
    while r < row_end:
        var nr = _F_ROWS if r + _F_ROWS <= row_end else 1
        var rows = w.unsafe_offset(r * bpr).unsafe_bitcast[Float32]()
        if not is_f32:
            for j in range(nr):
                unpack_row_f32(dtype, w.unsafe_offset((r + j) * bpr), scratch.unsafe_offset(j * nc), nc)
            rows = scratch
        if nr == _F_ROWS:
            _f32_rows[_F_ROWS](rows, nc, x, x_stride, nc, n_vec, out_ptr.unsafe_offset(r), out_stride, add)
        else:
            _f32_rows[1](rows, nc, x, x_stride, nc, n_vec, out_ptr.unsafe_offset(r), out_stride, add)
        r += nr
    scratch.unsafe_free()


def gemm_quant_rows(
    dtype: UInt32,
    w: BytePtr,
    row_start: Int,
    row_end: Int,
    nc: Int,
    x: FloatPtr,
    x_stride: Int,
    q8: BytePtr,
    q8_stride: Int,
    n_vec: Int,
    out_ptr: FloatPtr,
    out_stride: Int,
    add: Bool = False,
):
    """ out[t * out_stride + r] (+)= dot(weight row r, activation t) for r in [row_start, row_end).

    Q4_K / Q6_K with `nc % 256 == 0` read the pre-quantized `q8` vectors; every other format
    reads the float vectors `x`.
    """
    var bpr = (nc // Int(ggml_block_size(dtype))) * Int(ggml_type_size(dtype))
    if _is_float_tiled(dtype):
        _gemm_float_rows(dtype, w, row_start, row_end, nc, bpr, x, x_stride, n_vec, out_ptr, out_stride, add)
        return
    var integer = nc % 256 == 0 and (dtype == GGMLType.Q4_K or dtype == GGMLType.Q6_K)
    for r in range(row_start, row_end):
        var w_row = w.unsafe_offset(r * bpr)
        var t = 0
        if integer:
            while t + _TILE <= n_vec:
                var qv = q8.unsafe_offset(t * q8_stride)
                var o = out_ptr.unsafe_offset(t * out_stride + r)
                if dtype == GGMLType.Q4_K:
                    _q4k_row_tile[_TILE](w_row, qv, q8_stride, nc, o, out_stride, add)
                else:
                    _q6k_row_tile[_TILE](w_row, qv, q8_stride, nc, o, out_stride, add)
                t += _TILE
            while t < n_vec:
                var qv = q8.unsafe_offset(t * q8_stride)
                var o = out_ptr.unsafe_offset(t * out_stride + r)
                if dtype == GGMLType.Q4_K:
                    _q4k_row_tile[1](w_row, qv, q8_stride, nc, o, out_stride, add)
                else:
                    _q6k_row_tile[1](w_row, qv, q8_stride, nc, o, out_stride, add)
                t += 1
        else:
            while t < n_vec:
                var val = dot_quant_row(dtype, w_row, x.unsafe_offset(t * x_stride), nc)
                var o = out_ptr.unsafe_offset(t * out_stride + r)
                o[unsafe_offset=0] = (o[unsafe_offset=0] + val) if add else val
                t += 1

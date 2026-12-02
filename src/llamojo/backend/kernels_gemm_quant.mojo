""" Quantized weight-row x multi-token kernels for batched prompt prefill.

One Q4_K / Q6_K weight row is unpacked once per tile of `NV` Q8_K activation vectors, and each
weight row is reused across the whole token batch while it is still in L1. Integer sums are
accumulated exactly, so results match the single-vector `dot_q4_k_q8_k_row` /
`dot_q6_k_q8_k_row` kernels up to float summation order.
"""

from std.memory import Pointer, bitcast
from std.ffi import external_call
from std.collections import Array

from .isa import load_f16_scale
from .kernels_quant import BytePtr, FloatPtr, k4_scale, dot_quant_row
from ..types import GGMLType, ggml_type_size, ggml_block_size

comptime _I32x8 = SIMD[DType.int32, 8]
comptime _TILE = 4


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

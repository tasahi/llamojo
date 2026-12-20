""" Portable GPU GEMM Kernels for llamojo (`F32`, `BF16`, and `Q8_0`).\n
Uses standard Mojo 1.2 GPU kernels with F32 accumulation so the same code compiles
and runs across Ada (`sm_89`), RTX Blackwell (`sm_120`), and Ampere (`sm_80`/`sm_86`)
without any architecture-specific PTX or `sm_100a`-only instructions.
"""

from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceContext, DeviceBuffer
from std.memory import Pointer, bitcast

from ...types import GGMLType


def gemm_f32_kernel(
        w: Pointer[Float32, MutAnyOrigin],
        x: Pointer[Float32, MutAnyOrigin],
        out_ptr: Pointer[Float32, MutAnyOrigin],
        m: Int,
        n: Int,
        k: Int,
        add: Bool,
    ):
    """ Compute `out[t, r] (+)= dot(w[r, :], x[t, :])` for F32 weights."""
    var r = Int(block_idx.x * block_dim.x + thread_idx.x)
    var t = Int(block_idx.y * block_dim.y + thread_idx.y)
    if r >= m or t >= n:
        return
    var acc: Float32 = 0.0
    var w_off = r * k
    var x_off = t * k
    for i in range(k):
        acc += w[w_off + i] * x[x_off + i]
    var out_idx = t * m + r
    out_ptr[out_idx] = (out_ptr[out_idx] + acc) if add else acc


def gemm_bf16_kernel(
        w_u16: Pointer[UInt16, MutAnyOrigin],
        x: Pointer[Float32, MutAnyOrigin],
        out_ptr: Pointer[Float32, MutAnyOrigin],
        m: Int,
        n: Int,
        k: Int,
        add: Bool,
    ):
    """ Compute `out[t, r] (+)= dot(bf16_to_f32(w[r, :]), x[t, :])` with F32 accumulation."""
    var r = Int(block_idx.x * block_dim.x + thread_idx.x)
    var t = Int(block_idx.y * block_dim.y + thread_idx.y)
    if r >= m or t >= n:
        return
    var acc: Float32 = 0.0
    var w_off = r * k
    var x_off = t * k
    for i in range(k):
        var bits = UInt32(w_u16[w_off + i]) << 16
        var wf = bitcast[DType.float32](bits)
        acc += wf * x[x_off + i]
    var out_idx = t * m + r
    out_ptr[out_idx] = (out_ptr[out_idx] + acc) if add else acc


def gemm_q8_0_kernel(
        w_u8: Pointer[UInt8, MutAnyOrigin],
        x: Pointer[Float32, MutAnyOrigin],
        out_ptr: Pointer[Float32, MutAnyOrigin],
        m: Int,
        n: Int,
        k: Int,
        add: Bool,
    ):
    """ Compute `out[t, r] (+)= dot(dequant_q8_0(w[r, :]), x[t, :])` on-the-fly in registers."""
    var r = Int(block_idx.x * block_dim.x + thread_idx.x)
    var t = Int(block_idx.y * block_dim.y + thread_idx.y)
    if r >= m or t >= n:
        return
    var n_blocks = k // 32
    var bpr = n_blocks * 34
    var w_row = r * bpr
    var x_off = t * k
    var acc: Float32 = 0.0
    for blk in range(n_blocks):
        var bo = w_row + blk * 34
        var d_u16 = UInt16(w_u8[bo]) | (UInt16(w_u8[bo + 1]) << 8)
        var d = Float32(bitcast[DType.float16](d_u16))
        var xo = x_off + blk * 32
        var blk_sum: Float32 = 0.0
        for j in range(32):
            var q = Float32(bitcast[DType.int8](w_u8[bo + 2 + j]))
            blk_sum += q * x[xo + j]
        acc += blk_sum * d
    var out_idx = t * m + r
    out_ptr[out_idx] = (out_ptr[out_idx] + acc) if add else acc


def gpu_gemm(
        ctx: DeviceContext,
        dtype: UInt32,
        w: DeviceBuffer[DType.uint8],
        x: DeviceBuffer[DType.float32],
        out_ptr: DeviceBuffer[DType.float32],
        m: Int,
        n: Int,
        k: Int,
        add: Bool = False,
    ) raises:
    """ Launch portable GPU GEMM for `F32`, `BF16`, or `Q8_0` weights."""
    var bx = 256
    var gx = (m + bx - 1) // bx
    var gy = max(1, n)
    if dtype == GGMLType.BF16:
        ctx.enqueue_function[gemm_bf16_kernel, gemm_bf16_kernel](
            w.unsafe_ptr().bitcast[UInt16](),
            x.unsafe_ptr(),
            out_ptr.unsafe_ptr(),
            m, n, k, add,
            grid_dim=(gx, gy, 1),
            block_dim=(bx, 1, 1),
        )
    elif dtype == GGMLType.Q8_0:
        ctx.enqueue_function[gemm_q8_0_kernel, gemm_q8_0_kernel](
            w.unsafe_ptr(),
            x.unsafe_ptr(),
            out_ptr.unsafe_ptr(),
            m, n, k, add,
            grid_dim=(gx, gy, 1),
            block_dim=(bx, 1, 1),
        )
    else:
        ctx.enqueue_function[gemm_f32_kernel, gemm_f32_kernel](
            w.unsafe_ptr().bitcast[Float32](),
            x.unsafe_ptr(),
            out_ptr.unsafe_ptr(),
            m, n, k, add,
            grid_dim=(gx, gy, 1),
            block_dim=(bx, 1, 1),
        )

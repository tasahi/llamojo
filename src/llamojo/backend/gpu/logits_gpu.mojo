""" Portable GPU Logit Softcapping and On-Device Top-K + Rest LSE Extraction."""

from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceContext, DeviceBuffer
from std.math import exp, log, tanh
from std.memory import Pointer


def logit_softcap_gpu_kernel(
        logits: Pointer[Float32, MutAnyOrigin],
        n_elements: Int,
        cap: Float32,
    ):
    """ Apply `logits[i] = cap * tanh(logits[i] / cap)` in-place on device."""
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    if i >= n_elements or cap <= 0.0:
        return
    logits[i] = cap * tanh(logits[i] / cap)


def topk_rest_lse_gpu_kernel(
        logits: Pointer[Float32, MutAnyOrigin],
        topk_ids: Pointer[Int32, MutAnyOrigin],
        topk_vals: Pointer[Float32, MutAnyOrigin],
        rest_lse: Pointer[Float32, MutAnyOrigin],
        n_tokens: Int,
        vocab_size: Int,
        k: Int,
    ):
    """ Extract `[T, K]` top-K token IDs/logits and `[T]` rest log-sum-exp on device."""
    var t = Int(block_idx.x)
    if t >= n_tokens or Int(thread_idx.x) != 0:
        return
    var row_off = t * vocab_size
    var out_off = t * k

    var max_v: Float32 = -1e30
    for v in range(vocab_size):
        var val = logits[row_off + v]
        if val > max_v:
            max_v = val

    var total_exp: Float32 = 0.0
    for v in range(vocab_size):
        total_exp += exp(logits[row_off + v] - max_v)

    for j in range(k):
        topk_ids[out_off + j] = -1
        topk_vals[out_off + j] = Float32(-1e30)

    for v in range(vocab_size):
        var val = logits[row_off + v]
        if val > topk_vals[out_off + k - 1]:
            var pos = k - 1
            while pos > 0 and val > topk_vals[out_off + pos - 1]:
                topk_vals[out_off + pos] = topk_vals[out_off + pos - 1]
                topk_ids[out_off + pos] = topk_ids[out_off + pos - 1]
                pos -= 1
            topk_vals[out_off + pos] = val
            topk_ids[out_off + pos] = Int32(v)

    var topk_exp: Float32 = 0.0
    for j in range(k):
        if topk_ids[out_off + j] >= 0:
            topk_exp += exp(topk_vals[out_off + j] - max_v)

    var rem = total_exp - topk_exp
    if rem <= Float32(1e-30):
        rest_lse[t] = Float32(-1e30)
    else:
        rest_lse[t] = max_v + log(rem)


def gpu_apply_softcap_and_topk(
        ctx: DeviceContext,
        logits: DeviceBuffer[DType.float32],
        topk_ids: DeviceBuffer[DType.int32],
        topk_vals: DeviceBuffer[DType.float32],
        rest_lse: DeviceBuffer[DType.float32],
        n_tokens: Int,
        vocab_size: Int,
        k: Int,
        softcap: Float32 = 0.0,
    ) raises:
    """ Apply optional logit softcapping and extract top-K + rest LSE on device."""
    if softcap > 0.0:
        var total = n_tokens * vocab_size
        var bx = 256
        var gx = (total + bx - 1) // bx
        ctx.enqueue_function[logit_softcap_gpu_kernel, logit_softcap_gpu_kernel](
            logits.unsafe_ptr(),
            total,
            softcap,
            grid_dim=(gx, 1, 1),
            block_dim=(bx, 1, 1),
        )
    if k > 0:
        ctx.enqueue_function[topk_rest_lse_gpu_kernel, topk_rest_lse_gpu_kernel](
            logits.unsafe_ptr(),
            topk_ids.unsafe_ptr(),
            topk_vals.unsafe_ptr(),
            rest_lse.unsafe_ptr(),
            n_tokens,
            vocab_size,
            k,
            grid_dim=(n_tokens, 1, 1),
            block_dim=(1, 1, 1),
        )

""" Portable GPU Normalization, Residual, Activation, and Embedding Kernels for llamojo."""

from max.gpu import block_idx, block_dim, thread_idx
from std.math import exp, sqrt, tanh
from std.memory import Pointer


def rms_norm_gpu_kernel(
        out_ptr: Pointer[Float32, MutAnyOrigin],
        x: Pointer[Float32, MutAnyOrigin],
        weight: Pointer[Float32, MutAnyOrigin],
        n_tokens: Int,
        dim: Int,
        eps: Float32,
    ):
    """ Compute RMSNorm across `dim` for each token row `[n_tokens, dim]`."""
    var t = Int(block_idx.x)
    if t >= n_tokens or Int(thread_idx.x) != 0:
        return
    var off = t * dim
    var ss: Float32 = 0.0
    for i in range(dim):
        var v = x[off + i]
        ss += v * v
    var inv_rms = Float32(1.0) / sqrt(ss / Float32(dim) + eps)
    for i in range(dim):
        out_ptr[off + i] = x[off + i] * inv_rms * weight[i]


def rms_norm_per_head_gpu_kernel(
        x: Pointer[Float32, MutAnyOrigin],
        weight: Pointer[Float32, MutAnyOrigin],
        n_tokens: Int,
        n_heads: Int,
        head_dim: Int,
        eps: Float32,
    ):
    """ Compute in-place per-head RMSNorm (Gemma 4 Q/K norm) on `[n_tokens, n_heads, head_dim]`."""
    var t = Int(block_idx.y)
    var h = Int(block_idx.x)
    if t >= n_tokens or h >= n_heads or Int(thread_idx.x) != 0:
        return
    var off = (t * n_heads + h) * head_dim
    var ss: Float32 = 0.0
    for i in range(head_dim):
        var v = x[off + i]
        ss += v * v
    var inv_rms = Float32(1.0) / sqrt(ss / Float32(head_dim) + eps)
    for i in range(head_dim):
        x[off + i] = x[off + i] * inv_rms * weight[i]


def residual_scale_add_gpu_kernel(
        x: Pointer[Float32, MutAnyOrigin],
        delta: Pointer[Float32, MutAnyOrigin],
        scale: Float32,
        n_elements: Int,
    ):
    """ Compute `x[i] += scale * delta[i]` elementwise on device."""
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    if i >= n_elements:
        return
    x[i] += scale * delta[i]


def swiglu_gpu_kernel(
        gate: Pointer[Float32, MutAnyOrigin],
        up: Pointer[Float32, MutAnyOrigin],
        out_ptr: Pointer[Float32, MutAnyOrigin],
        n_elements: Int,
    ):
    """ Compute `out[i] = silu(gate[i]) * up[i]` elementwise on device."""
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    if i >= n_elements:
        return
    var g = gate[i]
    var sig = Float32(1.0) / (Float32(1.0) + exp(-g))
    out_ptr[i] = (g * sig) * up[i]


def geglu_tanh_gpu_kernel(
        gate: Pointer[Float32, MutAnyOrigin],
        up: Pointer[Float32, MutAnyOrigin],
        out_ptr: Pointer[Float32, MutAnyOrigin],
        n_elements: Int,
    ):
    """ Compute Gemma 4 tanh-GELU gate `out[i] = gelu_tanh(gate[i]) * up[i]` on device."""
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    if i >= n_elements:
        return
    comptime SQRT_2_OVER_PI: Float32 = 0.7978845608
    comptime GELU_COEF_A: Float32 = 0.044715
    var g = gate[i]
    var inner = SQRT_2_OVER_PI * g * (Float32(1.0) + GELU_COEF_A * g * g)
    var gelu_g = Float32(0.5) * g * (Float32(1.0) + tanh(inner))
    out_ptr[i] = gelu_g * up[i]


def token_embd_gather_f32_gpu_kernel(
        embd: Pointer[Float32, MutAnyOrigin],
        token_ids: Pointer[Int32, MutAnyOrigin],
        out_ptr: Pointer[Float32, MutAnyOrigin],
        n_tokens: Int,
        dim: Int,
    ):
    """ Gather F32 token embeddings `out[t, d] = embd[token_ids[t], d]` on device."""
    var d = Int(block_idx.x * block_dim.x + thread_idx.x)
    var t = Int(block_idx.y)
    if t >= n_tokens or d >= dim:
        return
    var tid = Int(token_ids[t])
    out_ptr[t * dim + d] = embd[tid * dim + d]

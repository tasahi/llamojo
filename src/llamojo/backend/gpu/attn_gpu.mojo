""" Portable GPU Attention, RoPE, and Device KV Cache Kernels for llamojo.\n
Supports:
- Interleaved, NeoX, and partial RoPE (`n_rot = 128` for Gemma 4 global layers)
- Batched KV cache writes into device-resident slot buffers
- Grouped-Query Attention (GQA) with per-layer `head_dim` (256 SWA / 512 global),
  sliding-window slot lists, weightless `v_norm`, and configurable `attn_scale`
"""

from max.gpu import block_idx, block_dim, thread_idx
from std.math import cos, exp, pow, sin, sqrt
from std.memory import Pointer


def rope_gpu_kernel(
        q: Pointer[Float32, MutAnyOrigin],
        k: Pointer[Float32, MutAnyOrigin],
        positions: Pointer[Int32, MutAnyOrigin],
        n_tokens: Int,
        n_heads: Int,
        n_kv_heads: Int,
        head_dim: Int,
        n_rot: Int,
        rope_theta: Float32,
        is_neox: Bool,
    ):
    """ Apply RoPE in-place on device for `n_tokens` across Q and K heads."""
    var t = Int(block_idx.y)
    var h = Int(block_idx.x)
    var i = Int(thread_idx.x)
    var rot_dims = n_rot if (n_rot > 0 and n_rot <= head_dim) else head_dim
    var half_rot = rot_dims // 2
    if t >= n_tokens or i >= half_rot:
        return

    var pos = Float32(positions[t])
    var inv_theta = Float32(1.0) / rope_theta
    var freq = pow(inv_theta, Float32(i * 2) / Float32(rot_dims))
    var angle = pos * freq
    var cos_a = cos(angle)
    var sin_a = sin(angle)
    var half_dim = head_dim // 2

    if h < n_heads:
        var q_head = t * n_heads * head_dim + h * head_dim
        var i0 = (q_head + i) if is_neox else (q_head + i * 2)
        var i1 = (q_head + i + half_dim) if is_neox else (q_head + i * 2 + 1)
        var q0 = q[i0]
        var q1 = q[i1]
        q[i0] = q0 * cos_a - q1 * sin_a
        q[i1] = q0 * sin_a + q1 * cos_a

    if h < n_kv_heads:
        var k_head = t * n_kv_heads * head_dim + h * head_dim
        var i0 = (k_head + i) if is_neox else (k_head + i * 2)
        var i1 = (k_head + i + half_dim) if is_neox else (k_head + i * 2 + 1)
        var k0 = k[i0]
        var k1 = k[i1]
        k[i0] = k0 * cos_a - k1 * sin_a
        k[i1] = k0 * sin_a + k1 * cos_a


def kv_write_gpu_kernel(
        k_in: Pointer[Float32, MutAnyOrigin],
        v_in: Pointer[Float32, MutAnyOrigin],
        k_cache: Pointer[Float32, MutAnyOrigin],
        v_cache: Pointer[Float32, MutAnyOrigin],
        slots: Pointer[Int32, MutAnyOrigin],
        n_tokens: Int,
        kv_dim: Int,
        layer_offset: Int,
    ):
    """ Write `n_tokens` K/V vectors into device KV cache at physical `slots[t]`."""
    var d = Int(block_idx.x * block_dim.x + thread_idx.x)
    var t = Int(block_idx.y)
    if t >= n_tokens or d >= kv_dim:
        return
    var slot = Int(slots[t])
    var dst = layer_offset + slot * kv_dim + d
    var src = t * kv_dim + d
    k_cache[dst] = k_in[src]
    v_cache[dst] = v_in[src]


def gqa_attn_gpu_kernel(
        q: Pointer[Float32, MutAnyOrigin],
        k_cache: Pointer[Float32, MutAnyOrigin],
        v_cache: Pointer[Float32, MutAnyOrigin],
        out_ptr: Pointer[Float32, MutAnyOrigin],
        attn_slots: Pointer[Int32, MutAnyOrigin],
        n_slots_per_tok: Pointer[Int32, MutAnyOrigin],
        max_slots: Int,
        n_tokens: Int,
        n_heads: Int,
        n_kv_heads: Int,
        head_dim: Int,
        kv_stride: Int,
        attn_scale: Float32,
        v_norm_eps: Float32,
    ):
    """ Compute slot-indexed causal GQA attention on device for `(token, head)` pairs."""
    var t = Int(block_idx.y)
    var h = Int(block_idx.x)
    if t >= n_tokens or h >= n_heads or Int(thread_idx.x) != 0:
        return

    var n_slots = Int(n_slots_per_tok[t])
    var out_off = t * n_heads * head_dim + h * head_dim
    if n_slots <= 0:
        for d in range(head_dim):
            out_ptr[out_off + d] = 0.0
        return

    var kv_mul = n_heads // n_kv_heads
    var kv_h = h // kv_mul
    var q_off = out_off
    var kv_head_off = kv_h * head_dim
    var scale = attn_scale if attn_scale > 0.0 else (Float32(1.0) / sqrt(Float32(head_dim)))
    var slot_base = t * max_slots

    var max_score: Float32 = -1e30
    for idx in range(n_slots):
        var slot = Int(attn_slots[slot_base + idx])
        var k_off = slot * kv_stride + kv_head_off
        var s: Float32 = 0.0
        for d in range(head_dim):
            s += q[q_off + d] * k_cache[k_off + d]
        s *= scale
        if s > max_score:
            max_score = s

    var sum_exp: Float32 = 0.0
    for idx in range(n_slots):
        var slot = Int(attn_slots[slot_base + idx])
        var k_off = slot * kv_stride + kv_head_off
        var s: Float32 = 0.0
        for d in range(head_dim):
            s += q[q_off + d] * k_cache[k_off + d]
        sum_exp += exp(s * scale - max_score)

    var inv_sum = Float32(1.0) / (sum_exp + Float32(1e-9))
    for d in range(head_dim):
        out_ptr[out_off + d] = 0.0

    for idx in range(n_slots):
        var slot = Int(attn_slots[slot_base + idx])
        var k_off = slot * kv_stride + kv_head_off
        var s: Float32 = 0.0
        for d in range(head_dim):
            s += q[q_off + d] * k_cache[k_off + d]
        var w = exp(s * scale - max_score) * inv_sum

        var v_scale: Float32 = 1.0
        if v_norm_eps > 0.0:
            var v_ss: Float32 = 0.0
            for d in range(head_dim):
                var vv = v_cache[k_off + d]
                v_ss += vv * vv
            v_scale = Float32(1.0) / sqrt(v_ss / Float32(head_dim) + v_norm_eps)

        for d in range(head_dim):
            out_ptr[out_off + d] += w * (v_cache[k_off + d] * v_scale)

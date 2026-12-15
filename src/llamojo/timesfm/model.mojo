""" TimesFM 2.5 Decoder Backbone, Attention, FFN & Output Heads (`src/llamojo/timesfm/model.mojo`)."""

from max.algorithm import parallelize
from std.math import exp, log, sqrt, cos, sin, pow
from std.memory import unsafe_memset_zero
from std.memory.alloc import unsafe_alloc
from std.sys.info import num_performance_cores

from ..types import null_ptr, ggml_type_size, ggml_block_size
from ..backend.kernels_norm_rope import rms_norm, silu
from ..backend.kernels_quant import BytePtr, FloatPtr, dot_quant_row
from .config import TimesFMConfig
from .loader import TimesFMLayerWeights, TimesFMHeadWeights, TimesFMModelWeights
from .patch import (
    TimesFMPatchBuffer,
    TimesFMTokenBuffer,
    timesfm_revin_denormalize,
)


@always_inline
def _softplus(x: Float32) -> Float32:
    """ Numerically stable softplus `log(1 + exp(x))`."""
    if x > 20.0:
        return x
    if x < -20.0:
        return exp(x)
    return log(1.0 + exp(x))


@always_inline
def _get_row_ptr(base: BytePtr, dtype: UInt32, row: Int, cols: Int) -> BytePtr:
    """ Compute byte pointer to `row` in a quantized or float 2D weight matrix."""
    var bs = Int(ggml_block_size(dtype))
    var ts = Int(ggml_type_size(dtype))
    var bytes_per_row = (cols // bs) * ts
    return base.unsafe_offset(row * bytes_per_row)


def _softmax(ptr: FloatPtr, n: Int):
    """ In-place numerically stable softmax over `n` floats."""
    if n <= 0:
        return
    var max_v = ptr[unsafe_offset=0]
    for i in range(1, n):
        var v = ptr[unsafe_offset=i]
        if v > max_v:
            max_v = v
    var sum_e: Float32 = 0.0
    for i in range(n):
        var e = exp(ptr[unsafe_offset=i] - max_v)
        ptr[unsafe_offset=i] = e
        sum_e += e
    var inv = Float32(1.0) / sum_e
    for i in range(n):
        ptr[unsafe_offset=i] *= inv


def _apply_rope_head(vec: FloatPtr, head_dim: Int, pos: Int, rope_theta: Float32):
    """ Apply half-split RoPE rotation in-place to a single head vector."""
    var half = head_dim // 2
    for i in range(half):
        var freq = Float32(1.0) / pow(rope_theta, Float32(2 * i) / Float32(head_dim))
        var angle = Float32(pos) * freq
        var c = cos(angle)
        var s = sin(angle)
        var x0 = vec[unsafe_offset=i]
        var x1 = vec[unsafe_offset=i + half]
        vec[unsafe_offset=i] = x0 * c - x1 * s
        vec[unsafe_offset=i + half] = x0 * s + x1 * c


struct TimesFMState(Movable):
    """ Pre-allocated activation scratchpad for TimesFM 2.5 inference."""
    var max_patches: Int
    var hidden_size: Int
    var intermediate_size: Int
    var n_workers: Int
    var qkv_buf: FloatPtr
    var q_all: FloatPtr
    var k_all: FloatPtr
    var v_all: FloatPtr
    var attn_scores: FloatPtr
    var attn_out: FloatPtr
    var norm_x: FloatPtr
    var sub_out: FloatPtr
    var ff_hidden: FloatPtr
    var head_hidden: FloatPtr

    def __init__(out self, config: TimesFMConfig, max_patches: Int = 64):
        """ Allocate scratchpad buffers for up to `max_patches`."""
        self.max_patches = max_patches
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        var perf_cores = num_performance_cores()
        self.n_workers = perf_cores if perf_cores > 1 else 1

        self.qkv_buf = unsafe_alloc[Float32](3 * self.hidden_size)
        self.q_all = unsafe_alloc[Float32](max_patches * self.hidden_size)
        self.k_all = unsafe_alloc[Float32](max_patches * self.hidden_size)
        self.v_all = unsafe_alloc[Float32](max_patches * self.hidden_size)
        self.attn_scores = unsafe_alloc[Float32](max_patches)
        self.attn_out = unsafe_alloc[Float32](self.hidden_size)
        self.norm_x = unsafe_alloc[Float32](self.hidden_size)
        self.sub_out = unsafe_alloc[Float32](self.hidden_size)
        self.ff_hidden = unsafe_alloc[Float32](self.intermediate_size)
        self.head_hidden = unsafe_alloc[Float32](self.hidden_size)

    def free(mut self):
        """ Free all scratchpad buffers."""
        if Int(self.qkv_buf) != 0:
            self.qkv_buf.unsafe_free()
            self.qkv_buf = null_ptr[Float32]()
        if Int(self.q_all) != 0:
            self.q_all.unsafe_free()
            self.q_all = null_ptr[Float32]()
        if Int(self.k_all) != 0:
            self.k_all.unsafe_free()
            self.k_all = null_ptr[Float32]()
        if Int(self.v_all) != 0:
            self.v_all.unsafe_free()
            self.v_all = null_ptr[Float32]()
        if Int(self.attn_scores) != 0:
            self.attn_scores.unsafe_free()
            self.attn_scores = null_ptr[Float32]()
        if Int(self.attn_out) != 0:
            self.attn_out.unsafe_free()
            self.attn_out = null_ptr[Float32]()
        if Int(self.norm_x) != 0:
            self.norm_x.unsafe_free()
            self.norm_x = null_ptr[Float32]()
        if Int(self.sub_out) != 0:
            self.sub_out.unsafe_free()
            self.sub_out = null_ptr[Float32]()
        if Int(self.ff_hidden) != 0:
            self.ff_hidden.unsafe_free()
            self.ff_hidden = null_ptr[Float32]()
        if Int(self.head_hidden) != 0:
            self.head_hidden.unsafe_free()
            self.head_hidden = null_ptr[Float32]()


def forward_timesfm_attention(
        lw: TimesFMLayerWeights,
        mut tokens: TimesFMTokenBuffer,
        b: Int,
        config: TimesFMConfig,
        mut state: TimesFMState,
    ):
    """ Evaluate TimesFM causal self-attention with QK-Norm, RoPE, `per_dim_scale`, and sandwich RMSNorm."""
    var d_model = config.hidden_size
    var num_heads = config.num_attention_heads
    var head_dim = config.head_dim
    var n_patches = tokens.n_patches
    var inv_sqrt_d = Float32(1.442695041) / sqrt(Float32(head_dim))

    # 1. Pre-RMSNorm, QKV projection, QK-Norm, RoPE, and per_dim_scale
    for p in range(n_patches):
        var tok_ptr = tokens.token_ptr(b, p)
        rms_norm(state.norm_x, tok_ptr, lw.pre_attn_norm_w, d_model, config.rms_norm_eps)

        for r in range(3 * d_model):
            var rptr = _get_row_ptr(lw.attn.qkv_w, lw.attn.dtype_qkv, r, d_model)
            state.qkv_buf[unsafe_offset=r] = dot_quant_row(lw.attn.dtype_qkv, rptr, state.norm_x, d_model)

        for h in range(num_heads):
            var q_head = state.q_all.unsafe_offset((p * num_heads + h) * head_dim)
            var k_head = state.k_all.unsafe_offset((p * num_heads + h) * head_dim)
            var v_head = state.v_all.unsafe_offset((p * num_heads + h) * head_dim)

            for d in range(head_dim):
                q_head[unsafe_offset=d] = state.qkv_buf[unsafe_offset=h * head_dim + d]
                k_head[unsafe_offset=d] = state.qkv_buf[unsafe_offset=d_model + h * head_dim + d]
                v_head[unsafe_offset=d] = state.qkv_buf[unsafe_offset=2 * d_model + h * head_dim + d]

            _apply_rope_head(q_head, head_dim, p, config.rope_theta)
            _apply_rope_head(k_head, head_dim, p, config.rope_theta)

            rms_norm(q_head, q_head, lw.attn.q_norm_w, head_dim, config.rms_norm_eps)
            rms_norm(k_head, k_head, lw.attn.k_norm_w, head_dim, config.rms_norm_eps)

            for d in range(head_dim):
                var scale_w = lw.attn.per_dim_scale_w[unsafe_offset=d]
                q_head[unsafe_offset=d] *= inv_sqrt_d * _softplus(scale_w)

    # 2. Causal attention, output projection, post-RMSNorm, and residual add
    for qp in range(n_patches):
        for h in range(num_heads):
            var q_head = state.q_all.unsafe_offset((qp * num_heads + h) * head_dim)
            var out_head = state.attn_out.unsafe_offset(h * head_dim)

            for kp in range(qp + 1):
                var k_head = state.k_all.unsafe_offset((kp * num_heads + h) * head_dim)
                var score: Float32 = 0.0
                for d in range(head_dim):
                    score += q_head[unsafe_offset=d] * k_head[unsafe_offset=d]
                state.attn_scores[unsafe_offset=kp] = score

            _softmax(state.attn_scores, qp + 1)

            for d in range(head_dim):
                out_head[unsafe_offset=d] = 0.0
            for kp in range(qp + 1):
                var w = state.attn_scores[unsafe_offset=kp]
                var v_head = state.v_all.unsafe_offset((kp * num_heads + h) * head_dim)
                for d in range(head_dim):
                    out_head[unsafe_offset=d] += w * v_head[unsafe_offset=d]

        for r in range(d_model):
            var rptr = _get_row_ptr(lw.attn.out_w, lw.attn.dtype_out, r, d_model)
            state.sub_out[unsafe_offset=r] = dot_quant_row(lw.attn.dtype_out, rptr, state.attn_out, d_model)

        rms_norm(state.sub_out, state.sub_out, lw.post_attn_norm_w, d_model, config.rms_norm_eps)
        var tok_ptr = tokens.token_ptr(b, qp)
        for d in range(d_model):
            tok_ptr[unsafe_offset=d] += state.sub_out[unsafe_offset=d]


def forward_timesfm_ffn(
        lw: TimesFMLayerWeights,
        mut tokens: TimesFMTokenBuffer,
        b: Int,
        config: TimesFMConfig,
        mut state: TimesFMState,
    ):
    """ Evaluate TimesFM FFN block (`ff0` -> SiLU -> `ff1`) with pre/post RMSNorm."""
    var d_model = config.hidden_size
    var ff_dim = config.intermediate_size
    var n_w = state.n_workers

    for p in range(tokens.n_patches):
        var tok_ptr = tokens.token_ptr(b, p)
        rms_norm(state.norm_x, tok_ptr, lw.pre_ff_norm_w, d_model, config.rms_norm_eps)

        def ff0_worker(wid: Int) {imm}:
            var chunk = (ff_dim + n_w - 1) // n_w
            var r0 = wid * chunk
            var r1 = min(r0 + chunk, ff_dim)
            for r in range(r0, r1):
                var rptr = _get_row_ptr(lw.ff0_w, lw.dtype_ff0, r, d_model)
                var v = dot_quant_row(lw.dtype_ff0, rptr, state.norm_x, d_model)
                state.ff_hidden[unsafe_offset=r] = silu(v)

        if n_w > 1:
            parallelize(ff0_worker, n_w, n_w)
        else:
            ff0_worker(0)

        def ff1_worker(wid: Int) {imm}:
            var chunk = (d_model + n_w - 1) // n_w
            var r0 = wid * chunk
            var r1 = min(r0 + chunk, d_model)
            for r in range(r0, r1):
                var rptr = _get_row_ptr(lw.ff1_w, lw.dtype_ff1, r, ff_dim)
                state.sub_out[unsafe_offset=r] = dot_quant_row(lw.dtype_ff1, rptr, state.ff_hidden, ff_dim)

        if n_w > 1:
            parallelize(ff1_worker, n_w, n_w)
        else:
            ff1_worker(0)

        rms_norm(state.sub_out, state.sub_out, lw.post_ff_norm_w, d_model, config.rms_norm_eps)
        for d in range(d_model):
            tok_ptr[unsafe_offset=d] += state.sub_out[unsafe_offset=d]


def forward_timesfm_block(
        lw: TimesFMLayerWeights,
        mut tokens: TimesFMTokenBuffer,
        b: Int,
        config: TimesFMConfig,
        mut state: TimesFMState,
    ):
    """ Evaluate a single TimesFM decoder layer (causal attention + FFN)."""
    forward_timesfm_attention(lw, tokens, b, config, state)
    forward_timesfm_ffn(lw, tokens, b, config, state)


def forward_timesfm_head(
        head: TimesFMHeadWeights,
        token_ptr: FloatPtr,
        out_ptr: FloatPtr,
        out_dim: Int,
        hidden_size: Int,
        mu: Float32,
        sigma: Float32,
        scratch_hidden: FloatPtr,
    ):
    """ Evaluate a TimesFM ResidualBlock output head and invert RevIN scaling."""
    for i in range(hidden_size):
        var rptr = _get_row_ptr(head.hidden_w, head.dtype_hidden, i, hidden_size)
        scratch_hidden[unsafe_offset=i] = silu(dot_quant_row(head.dtype_hidden, rptr, token_ptr, hidden_size))

    for i in range(out_dim):
        var rptr_o = _get_row_ptr(head.output_w, head.dtype_output, i, hidden_size)
        var rptr_r = _get_row_ptr(head.residual_w, head.dtype_residual, i, hidden_size)
        var val = dot_quant_row(head.dtype_output, rptr_o, scratch_hidden, hidden_size) + dot_quant_row(
            head.dtype_residual, rptr_r, token_ptr, hidden_size
        )
        out_ptr[unsafe_offset=i] = timesfm_revin_denormalize(val, mu, sigma)


def forward_timesfm(
        weights: TimesFMModelWeights,
        mut tokens: TimesFMTokenBuffer,
        patch_buf: TimesFMPatchBuffer,
        config: TimesFMConfig,
        out_point: FloatPtr,
        out_quantiles: FloatPtr,
        mut state: TimesFMState,
    ):
    """ Evaluate the full TimesFM 2.5 decoder stack and point/quantile output heads."""
    var n_patches = tokens.n_patches
    var n_ch = config.output_channels()
    var pt_dim = config.horizon_length * n_ch
    var q_dim = config.quantile_horizon_length * n_ch

    for b in range(tokens.batch_size):
        for l_idx in range(len(weights.layers)):
            forward_timesfm_block(weights.layers[l_idx], tokens, b, config, state)

        var last_tok = tokens.token_ptr(b, n_patches - 1)
        var mu = patch_buf.get_mu(b, n_patches - 1)
        var sigma = patch_buf.get_sigma(b, n_patches - 1)

        if Int(out_point) != 0:
            forward_timesfm_head(
                weights.head_point,
                last_tok,
                out_point.unsafe_offset(b * pt_dim),
                pt_dim,
                config.hidden_size,
                mu,
                sigma,
                state.head_hidden,
            )

        if Int(out_quantiles) != 0:
            forward_timesfm_head(
                weights.head_quantiles,
                last_tok,
                out_quantiles.unsafe_offset(b * q_dim),
                q_dim,
                config.hidden_size,
                mu,
                sigma,
                state.head_hidden,
            )

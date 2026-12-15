""" Time-Series Patchification, Binary Masking, and Causal RevIN for TimesFM 2.5 (`src/llamojo/timesfm/patch.mojo`)."""

from std.math import isnan, isinf, sqrt
from std.memory import unsafe_memset_zero
from std.memory.alloc import unsafe_alloc

from ..types import null_ptr, ggml_type_size, ggml_block_size
from ..backend.kernels_norm_rope import silu
from ..backend.kernels_quant import BytePtr, FloatPtr, dot_quant_row
from .config import TimesFMConfig
from .loader import TimesFMTokenizerWeights


@always_inline
def timesfm_revin_normalize(val: Float32, mu: Float32, sigma: Float32, is_obs: Bool) -> Float32:
    """ Normalize an observed value via RevIN `(val - mu) / sigma`, returning `0.0` if masked."""
    if not is_obs:
        return 0.0
    return (val - mu) / sigma


@always_inline
def timesfm_revin_denormalize(y: Float32, mu: Float32, sigma: Float32) -> Float32:
    """ Invert RevIN normalization back to physical units: `mu + sigma * y`."""
    return mu + sigma * y


struct TimesFMCausalRevINStats(Movable):
    """ Causal per-patch Welford running mean and standard deviation for TimesFM RevIN."""
    var n_patches: Int
    var mu: FloatPtr
    var sigma: FloatPtr

    def __init__(out self, n_patches: Int):
        """ Allocate causal RevIN mean and scale arrays for `n_patches`."""
        self.n_patches = n_patches
        self.mu = unsafe_alloc[Float32](n_patches)
        self.sigma = unsafe_alloc[Float32](n_patches)
        unsafe_memset_zero(self.mu, n_patches)
        for i in range(n_patches):
            self.sigma[unsafe_offset=i] = 1.0

    def free(mut self):
        """ Free causal RevIN statistics buffers."""
        if Int(self.mu) != 0:
            self.mu.unsafe_free()
            self.mu = null_ptr[Float32]()
        if Int(self.sigma) != 0:
            self.sigma.unsafe_free()
            self.sigma = null_ptr[Float32]()

    def compute(
            mut self,
            series: FloatPtr,
            t_len: Int,
            pad_len: Int,
            patch_size: Int,
            minimum_scale: Float32 = 1e-5,
        ):
        """ Compute causal running `(mu, sigma)` at each `patch_size` boundary."""
        var w: Float32 = 0.0
        var mean: Float32 = 0.0
        var m2: Float32 = 0.0
        var cur_patch = 0
        var t_total = pad_len + t_len

        for t in range(t_total):
            if t >= pad_len:
                var val = series[unsafe_offset=t - pad_len]
                if not isnan(val) and not isinf(val):
                    w += 1.0
                    var delta = val - mean
                    mean += delta / w
                    m2 += delta * (val - mean)

            if (t + 1) % patch_size == 0 and cur_patch < self.n_patches:
                self.mu[unsafe_offset=cur_patch] = mean
                var var_val: Float32 = 0.0
                if w > 1.0:
                    var_val = m2 / (w - 1.0)
                var s = sqrt(var_val)
                if s < minimum_scale:
                    s = minimum_scale
                self.sigma[unsafe_offset=cur_patch] = s
                cur_patch += 1


struct TimesFMPatchBuffer(Movable):
    """ Stores packed `[32 normalized values, 32 missingness flags]` vectors and per-patch `(mu, sigma)`."""
    var batch_size: Int
    var n_patches: Int
    var patch_size: Int
    var in_dim: Int
    var packed_data: FloatPtr
    var mu_data: FloatPtr
    var sigma_data: FloatPtr

    def __init__(out self, batch_size: Int, n_patches: Int, patch_size: Int = 32):
        """ Allocate packed 64-dim patch vectors and RevIN stat buffers."""
        self.batch_size = batch_size
        self.n_patches = n_patches
        self.patch_size = patch_size
        self.in_dim = patch_size * 2

        var total_packed = batch_size * n_patches * self.in_dim
        self.packed_data = unsafe_alloc[Float32](total_packed)
        unsafe_memset_zero(self.packed_data, total_packed)

        var total_stats = batch_size * n_patches
        self.mu_data = unsafe_alloc[Float32](total_stats)
        self.sigma_data = unsafe_alloc[Float32](total_stats)
        unsafe_memset_zero(self.mu_data, total_stats)
        for i in range(total_stats):
            self.sigma_data[unsafe_offset=i] = 1.0

    def free(mut self):
        """ Free packed patch and RevIN stat buffers."""
        if Int(self.packed_data) != 0:
            self.packed_data.unsafe_free()
            self.packed_data = null_ptr[Float32]()
        if Int(self.mu_data) != 0:
            self.mu_data.unsafe_free()
            self.mu_data = null_ptr[Float32]()
        if Int(self.sigma_data) != 0:
            self.sigma_data.unsafe_free()
            self.sigma_data = null_ptr[Float32]()

    @always_inline
    def patch_ptr(self, b: Int, p: Int) -> FloatPtr:
        """ Return pointer to packed `in_dim` vector for batch `b` and patch `p`."""
        return self.packed_data.unsafe_offset((b * self.n_patches + p) * self.in_dim)

    @always_inline
    def get_mu(self, b: Int, p: Int) -> Float32:
        """ Return causal RevIN mean for batch `b` and patch `p`."""
        return self.mu_data[unsafe_offset=b * self.n_patches + p]

    @always_inline
    def get_sigma(self, b: Int, p: Int) -> Float32:
        """ Return causal RevIN standard deviation for batch `b` and patch `p`."""
        return self.sigma_data[unsafe_offset=b * self.n_patches + p]

    @always_inline
    def set_stat(mut self, b: Int, p: Int, mu: Float32, sigma: Float32):
        """ Store causal RevIN `(mu, sigma)` for batch `b` and patch `p`."""
        var idx = b * self.n_patches + p
        self.mu_data[unsafe_offset=idx] = mu
        self.sigma_data[unsafe_offset=idx] = sigma


struct TimesFMTokenBuffer(Movable):
    """ Container for projected TimesFM patch embeddings of shape `[batch_size, n_patches, hidden_size]`."""
    var batch_size: Int
    var n_patches: Int
    var hidden_size: Int
    var data: FloatPtr

    def __init__(out self, batch_size: Int, n_patches: Int, hidden_size: Int):
        """ Allocate token embedding buffer."""
        self.batch_size = batch_size
        self.n_patches = n_patches
        self.hidden_size = hidden_size
        var total = batch_size * n_patches * hidden_size
        self.data = unsafe_alloc[Float32](total)
        unsafe_memset_zero(self.data, total)

    def free(mut self):
        """ Free token embedding buffer."""
        if Int(self.data) != 0:
            self.data.unsafe_free()
            self.data = null_ptr[Float32]()

    @always_inline
    def token_ptr(self, b: Int, p: Int) -> FloatPtr:
        """ Return pointer to the `hidden_size` embedding for batch `b` and patch `p`."""
        return self.data.unsafe_offset((b * self.n_patches + p) * self.hidden_size)


struct TimesFMPatchifyResult(Movable):
    """ Result of `timesfm_patchify_and_embed` holding embedded tokens and RevIN patch stats."""
    var tokens: TimesFMTokenBuffer
    var patch_buf: TimesFMPatchBuffer

    def __init__(out self, var tokens: TimesFMTokenBuffer, var patch_buf: TimesFMPatchBuffer):
        """ Store embedded tokens alongside their patch normalization buffer."""
        self.tokens = tokens^
        self.patch_buf = patch_buf^

    def free(mut self):
        """ Free both token and patch buffers."""
        self.tokens.free()
        self.patch_buf.free()


@always_inline
def _get_row_ptr(base: BytePtr, dtype: UInt32, row: Int, cols: Int) -> BytePtr:
    """ Compute byte pointer to `row` in a quantized or float 2D weight matrix."""
    var bs = Int(ggml_block_size(dtype))
    var ts = Int(ggml_type_size(dtype))
    var bytes_per_row = (cols // bs) * ts
    return base.unsafe_offset(row * bytes_per_row)


def forward_timesfm_tokenizer(
        weights: TimesFMTokenizerWeights,
        in_vec: FloatPtr,
        out_vec: FloatPtr,
        scratch_hidden: FloatPtr,
        hidden_size: Int,
        in_dim: Int = 64,
    ):
    """ Evaluate TimesFM 2.5 ResidualBlock tokenizer: `output(silu(hidden(x))) + residual(x)`."""
    # 1. hidden = silu(W_hidden @ x + b_hidden)
    for i in range(hidden_size):
        var rptr = _get_row_ptr(weights.hidden_w, weights.dtype_hidden, i, in_dim)
        var dot_val = dot_quant_row(weights.dtype_hidden, rptr, in_vec, in_dim)
        var bias_val: Float32 = 0.0
        if Int(weights.hidden_b) != 0:
            bias_val = weights.hidden_b[unsafe_offset=i]
        scratch_hidden[unsafe_offset=i] = silu(dot_val + bias_val)

    # 2. out = W_output @ hidden + b_output
    for i in range(hidden_size):
        var rptr = _get_row_ptr(weights.output_w, weights.dtype_output, i, hidden_size)
        var dot_val = dot_quant_row(weights.dtype_output, rptr, scratch_hidden, hidden_size)
        var bias_val: Float32 = 0.0
        if Int(weights.output_b) != 0:
            bias_val = weights.output_b[unsafe_offset=i]
        out_vec[unsafe_offset=i] = dot_val + bias_val

    # 3. out += W_residual @ x + b_residual
    for i in range(hidden_size):
        var rptr = _get_row_ptr(weights.residual_w, weights.dtype_residual, i, in_dim)
        var dot_val = dot_quant_row(weights.dtype_residual, rptr, in_vec, in_dim)
        var bias_val: Float32 = 0.0
        if Int(weights.residual_b) != 0:
            bias_val = weights.residual_b[unsafe_offset=i]
        out_vec[unsafe_offset=i] += dot_val + bias_val


def timesfm_patchify_and_embed(
        context: FloatPtr,
        batch_size: Int,
        t_context: Int,
        config: TimesFMConfig,
        tokenizer: TimesFMTokenizerWeights,
    ) raises -> TimesFMPatchifyResult:
    """ Left-pad `context` to a multiple of `patch_length`, apply causal RevIN, and tokenize."""
    var ps = config.patch_length
    var pad_len = 0
    if t_context % ps != 0:
        pad_len = ps - (t_context % ps)

    var t_padded = pad_len + t_context
    var n_patches = t_padded // ps

    var patch_buf = TimesFMPatchBuffer(batch_size, n_patches, ps)
    var tokens = TimesFMTokenBuffer(batch_size, n_patches, config.hidden_size)
    var scratch_hidden = unsafe_alloc[Float32](config.hidden_size)

    for b in range(batch_size):
        var series_ptr = context.unsafe_offset(b * t_context)
        var stats = TimesFMCausalRevINStats(n_patches)
        stats.compute(series_ptr, t_context, pad_len, ps, 1e-5)

        for p in range(n_patches):
            var mu = stats.mu[unsafe_offset=p]
            var sigma = stats.sigma[unsafe_offset=p]
            patch_buf.set_stat(b, p, mu, sigma)

            var p_vec = patch_buf.patch_ptr(b, p)
            for k in range(ps):
                var t_idx = p * ps + k
                var val: Float32 = 0.0
                var is_obs = False
                if t_idx >= pad_len:
                    var raw_val = series_ptr[unsafe_offset=t_idx - pad_len]
                    if not isnan(raw_val) and not isinf(raw_val):
                        val = raw_val
                        is_obs = True

                p_vec[unsafe_offset=k] = timesfm_revin_normalize(val, mu, sigma, is_obs)
                p_vec[unsafe_offset=ps + k] = 0.0 if is_obs else 1.0

            var out_token = tokens.token_ptr(b, p)
            forward_timesfm_tokenizer(tokenizer, p_vec, out_token, scratch_hidden, config.hidden_size, ps * 2)

        stats.free()

    scratch_hidden.unsafe_free()
    return TimesFMPatchifyResult(tokens^, patch_buf^)

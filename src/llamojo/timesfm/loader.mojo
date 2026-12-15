""" Zero-copy GGUF Tensor Loader for TimesFM 2.5 (`src/llamojo/timesfm/loader.mojo`)."""

from std.collections import List
from std.memory import Pointer

from llamojo.gguf import (
    GGUFContext,
    GGUFTensorInfo,
    GGMLType,
    BytePtr,
)
from .config import TimesFMConfig

comptime FloatPtr = Pointer[Float32, MutUntrackedOrigin]


struct TimesFMTokenizerWeights(Copyable, Movable):
    """ Weights for the ResidualBlock input patch tokenizer (`64 -> hidden_size`)."""
    var hidden_w: BytePtr
    var hidden_b: FloatPtr
    var output_w: BytePtr
    var output_b: FloatPtr
    var residual_w: BytePtr
    var residual_b: FloatPtr
    var dtype_hidden: UInt32
    var dtype_output: UInt32
    var dtype_residual: UInt32

    def __init__(out self):
        """ Initialize `TimesFMTokenizerWeights` with null pointers."""
        var z = 0
        self.hidden_w = BytePtr(unsafe_from_address=z)
        self.hidden_b = FloatPtr(unsafe_from_address=z)
        self.output_w = BytePtr(unsafe_from_address=z)
        self.output_b = FloatPtr(unsafe_from_address=z)
        self.residual_w = BytePtr(unsafe_from_address=z)
        self.residual_b = FloatPtr(unsafe_from_address=z)
        self.dtype_hidden = GGMLType.F32
        self.dtype_output = GGMLType.F32
        self.dtype_residual = GGMLType.F32


struct TimesFMAttentionWeights(Copyable, Movable):
    """ Weights for a single TimesFM causal self-attention block with QK-Norm and per-dim scale."""
    var qkv_w: BytePtr
    var out_w: BytePtr
    var q_norm_w: FloatPtr
    var k_norm_w: FloatPtr
    var per_dim_scale_w: FloatPtr
    var dtype_qkv: UInt32
    var dtype_out: UInt32

    def __init__(out self):
        """ Initialize `TimesFMAttentionWeights` with null pointers."""
        var z = 0
        self.qkv_w = BytePtr(unsafe_from_address=z)
        self.out_w = BytePtr(unsafe_from_address=z)
        self.q_norm_w = FloatPtr(unsafe_from_address=z)
        self.k_norm_w = FloatPtr(unsafe_from_address=z)
        self.per_dim_scale_w = FloatPtr(unsafe_from_address=z)
        self.dtype_qkv = GGMLType.F32
        self.dtype_out = GGMLType.F32


struct TimesFMLayerWeights(Copyable, Movable):
    """ Complete weights for one TimesFM decoder layer."""
    var pre_attn_norm_w: FloatPtr
    var post_attn_norm_w: FloatPtr
    var pre_ff_norm_w: FloatPtr
    var post_ff_norm_w: FloatPtr
    var attn: TimesFMAttentionWeights
    var ff0_w: BytePtr
    var ff1_w: BytePtr
    var dtype_ff0: UInt32
    var dtype_ff1: UInt32

    def __init__(out self):
        """ Initialize `TimesFMLayerWeights` with null pointers."""
        var z = 0
        self.pre_attn_norm_w = FloatPtr(unsafe_from_address=z)
        self.post_attn_norm_w = FloatPtr(unsafe_from_address=z)
        self.pre_ff_norm_w = FloatPtr(unsafe_from_address=z)
        self.post_ff_norm_w = FloatPtr(unsafe_from_address=z)
        self.attn = TimesFMAttentionWeights()
        self.ff0_w = BytePtr(unsafe_from_address=z)
        self.ff1_w = BytePtr(unsafe_from_address=z)
        self.dtype_ff0 = GGMLType.F32
        self.dtype_ff1 = GGMLType.F32


struct TimesFMHeadWeights(Copyable, Movable):
    """ Weights for an output projection ResidualBlock (point or continuous quantiles)."""
    var hidden_w: BytePtr
    var output_w: BytePtr
    var residual_w: BytePtr
    var dtype_hidden: UInt32
    var dtype_output: UInt32
    var dtype_residual: UInt32

    def __init__(out self):
        """ Initialize `TimesFMHeadWeights` with null pointers."""
        var z = 0
        self.hidden_w = BytePtr(unsafe_from_address=z)
        self.output_w = BytePtr(unsafe_from_address=z)
        self.residual_w = BytePtr(unsafe_from_address=z)
        self.dtype_hidden = GGMLType.F32
        self.dtype_output = GGMLType.F32
        self.dtype_residual = GGMLType.F32


struct TimesFMModelWeights(Movable):
    """ Top-level container holding all zero-copy TimesFM 2.5 weight pointers."""
    var tokenizer: TimesFMTokenizerWeights
    var layers: List[TimesFMLayerWeights]
    var head_point: TimesFMHeadWeights
    var head_quantiles: TimesFMHeadWeights
    var total_bytes: Int
    var n_tensors: Int

    def __init__(out self):
        """ Initialize an empty `TimesFMModelWeights` container."""
        self.tokenizer = TimesFMTokenizerWeights()
        self.layers = List[TimesFMLayerWeights]()
        self.head_point = TimesFMHeadWeights()
        self.head_quantiles = TimesFMHeadWeights()
        self.total_bytes = 0
        self.n_tensors = 0


def _get_tensor_or_fail(ctx: GGUFContext, name: String) raises -> GGUFTensorInfo:
    """ Look up a required tensor in `GGUFContext` or raise an error."""
    var t = ctx.get_tensor(name)
    if Int(t.data_ptr) == 0:
        raise Error("Missing required TimesFM GGUF tensor: " + name)
    return t^


def _as_float_ptr(t: GGUFTensorInfo) -> FloatPtr:
    """ Cast a `GGUFTensorInfo` data pointer to `FloatPtr`."""
    return t.data_ptr.unsafe_bitcast[Float32]()


def load_timesfm_weights(ctx: GGUFContext, config: TimesFMConfig) raises -> TimesFMModelWeights:
    """ Extract and validate all required TimesFM 2.5 tensor pointers from `GGUFContext`."""
    var weights = TimesFMModelWeights()
    weights.total_bytes = Int(ctx.file_size)
    weights.n_tensors = len(ctx.tensors)

    # 1. Tokenizer ResidualBlock
    var tok_hw = _get_tensor_or_fail(ctx, "timesfm.tokenizer.hidden.weight")
    var tok_hb = _get_tensor_or_fail(ctx, "timesfm.tokenizer.hidden.bias")
    var tok_ow = _get_tensor_or_fail(ctx, "timesfm.tokenizer.output.weight")
    var tok_ob = _get_tensor_or_fail(ctx, "timesfm.tokenizer.output.bias")
    var tok_rw = _get_tensor_or_fail(ctx, "timesfm.tokenizer.residual.weight")
    var tok_rb = _get_tensor_or_fail(ctx, "timesfm.tokenizer.residual.bias")

    weights.tokenizer.hidden_w = tok_hw.data_ptr
    weights.tokenizer.hidden_b = _as_float_ptr(tok_hb)
    weights.tokenizer.output_w = tok_ow.data_ptr
    weights.tokenizer.output_b = _as_float_ptr(tok_ob)
    weights.tokenizer.residual_w = tok_rw.data_ptr
    weights.tokenizer.residual_b = _as_float_ptr(tok_rb)
    weights.tokenizer.dtype_hidden = tok_hw.dtype
    weights.tokenizer.dtype_output = tok_ow.dtype
    weights.tokenizer.dtype_residual = tok_rw.dtype

    # 2. Transformer Layers
    for i in range(config.num_hidden_layers):
        var lw = TimesFMLayerWeights()
        var p = "blk." + String(i) + "."

        lw.pre_attn_norm_w = _as_float_ptr(_get_tensor_or_fail(ctx, p + "pre_attn_norm.weight"))
        lw.post_attn_norm_w = _as_float_ptr(_get_tensor_or_fail(ctx, p + "post_attn_norm.weight"))
        lw.pre_ff_norm_w = _as_float_ptr(_get_tensor_or_fail(ctx, p + "pre_ff_norm.weight"))
        lw.post_ff_norm_w = _as_float_ptr(_get_tensor_or_fail(ctx, p + "post_ff_norm.weight"))

        var qkv = _get_tensor_or_fail(ctx, p + "attn.qkv.weight")
        var out_w = _get_tensor_or_fail(ctx, p + "attn.out.weight")
        lw.attn.qkv_w = qkv.data_ptr
        lw.attn.out_w = out_w.data_ptr
        lw.attn.dtype_qkv = qkv.dtype
        lw.attn.dtype_out = out_w.dtype
        lw.attn.q_norm_w = _as_float_ptr(_get_tensor_or_fail(ctx, p + "attn.q_norm.weight"))
        lw.attn.k_norm_w = _as_float_ptr(_get_tensor_or_fail(ctx, p + "attn.k_norm.weight"))
        lw.attn.per_dim_scale_w = _as_float_ptr(_get_tensor_or_fail(ctx, p + "attn.per_dim_scale.weight"))

        var ff0 = _get_tensor_or_fail(ctx, p + "ff0.weight")
        var ff1 = _get_tensor_or_fail(ctx, p + "ff1.weight")
        lw.ff0_w = ff0.data_ptr
        lw.ff1_w = ff1.data_ptr
        lw.dtype_ff0 = ff0.dtype
        lw.dtype_ff1 = ff1.dtype

        weights.layers.append(lw^)

    # 3. Point & Quantile Output Heads
    var hp_h = _get_tensor_or_fail(ctx, "timesfm.head_point.hidden.weight")
    var hp_o = _get_tensor_or_fail(ctx, "timesfm.head_point.output.weight")
    var hp_r = _get_tensor_or_fail(ctx, "timesfm.head_point.residual.weight")
    weights.head_point.hidden_w = hp_h.data_ptr
    weights.head_point.output_w = hp_o.data_ptr
    weights.head_point.residual_w = hp_r.data_ptr
    weights.head_point.dtype_hidden = hp_h.dtype
    weights.head_point.dtype_output = hp_o.dtype
    weights.head_point.dtype_residual = hp_r.dtype

    var hq_h = _get_tensor_or_fail(ctx, "timesfm.head_quantiles.hidden.weight")
    var hq_o = _get_tensor_or_fail(ctx, "timesfm.head_quantiles.output.weight")
    var hq_r = _get_tensor_or_fail(ctx, "timesfm.head_quantiles.residual.weight")
    weights.head_quantiles.hidden_w = hq_h.data_ptr
    weights.head_quantiles.output_w = hq_o.data_ptr
    weights.head_quantiles.residual_w = hq_r.data_ptr
    weights.head_quantiles.dtype_hidden = hq_h.dtype
    weights.head_quantiles.dtype_output = hq_o.dtype
    weights.head_quantiles.dtype_residual = hq_r.dtype

    return weights^

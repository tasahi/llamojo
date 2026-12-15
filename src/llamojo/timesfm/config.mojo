""" TimesFM 2.5 Configuration & GGUF Metadata Parser (`src/llamojo/timesfm/config.mojo`)."""

from std.collections import List
from llamojo.gguf import GGUFContext, GGUFValueType


struct TimesFMConfig(Copyable, Movable):
    """ Hyperparameters and runtime configuration for TimesFM 2.5 models."""
    var arch: String
    var name: String
    var context_length: Int
    var patch_length: Int
    var horizon_length: Int
    var quantile_horizon_length: Int
    var hidden_size: Int
    var intermediate_size: Int
    var num_hidden_layers: Int
    var num_attention_heads: Int
    var head_dim: Int
    var rms_norm_eps: Float32
    var rope_theta: Float32
    var quantiles: List[Float32]

    def __init__(out self):
        """ Initialize `TimesFMConfig` with TimesFM 2.5 (200M) defaults."""
        self.arch = "timesfm"
        self.name = "timesfm-2.5-200m"
        self.context_length = 16384
        self.patch_length = 32
        self.horizon_length = 128
        self.quantile_horizon_length = 1024
        self.hidden_size = 1280
        self.intermediate_size = 1280
        self.num_hidden_layers = 20
        self.num_attention_heads = 16
        self.head_dim = 80
        self.rms_norm_eps = 1e-6
        self.rope_theta = 10000.0
        self.quantiles = List[Float32]()
        self.quantiles.append(0.1)
        self.quantiles.append(0.2)
        self.quantiles.append(0.3)
        self.quantiles.append(0.4)
        self.quantiles.append(0.5)
        self.quantiles.append(0.6)
        self.quantiles.append(0.7)
        self.quantiles.append(0.8)
        self.quantiles.append(0.9)

    @staticmethod
    def from_gguf(ctx: GGUFContext) raises -> Self:
        """ Parse `TimesFMConfig` from loaded GGUF context metadata."""
        var cfg = Self()
        cfg.arch = ctx.get_string("general.architecture", "timesfm")
        cfg.name = ctx.get_string("general.name", "timesfm")
        cfg.context_length = ctx.get_int("timesfm.context_length", 16384)
        cfg.patch_length = ctx.get_int("timesfm.patch_length", 32)
        cfg.horizon_length = ctx.get_int("timesfm.horizon_length", 128)
        cfg.quantile_horizon_length = ctx.get_int("timesfm.quantile_horizon_length", 1024)
        cfg.hidden_size = ctx.get_int("timesfm.hidden_size", 1280)
        cfg.intermediate_size = ctx.get_int("timesfm.intermediate_size", 1280)
        cfg.num_hidden_layers = ctx.get_int("timesfm.num_hidden_layers", 20)
        cfg.num_attention_heads = ctx.get_int("timesfm.num_attention_heads", 16)
        cfg.head_dim = ctx.get_int("timesfm.head_dim", 80)
        cfg.rms_norm_eps = ctx.get_float("timesfm.rms_norm_eps", 1e-6)

        var q_opt = ctx.metadata.find("timesfm.quantiles")
        if q_opt:
            ref val = q_opt.value()
            if val.vtype == GGUFValueType.ARRAY and len(val.float_arr) > 0:
                cfg.quantiles = List[Float32]()
                for i in range(len(val.float_arr)):
                    cfg.quantiles.append(val.float_arr[i])

        return cfg^

    @always_inline
    def num_quantiles(self) -> Int:
        """ Return the number of quantile levels (default 9)."""
        return len(self.quantiles)

    @always_inline
    def output_channels(self) -> Int:
        """ Return total output channels per step: 1 point channel + `num_quantiles()`."""
        return 1 + len(self.quantiles)

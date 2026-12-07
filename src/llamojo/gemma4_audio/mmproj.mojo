""" Pure-Mojo `mmproj` GGUF Loader & `ClippableLinear` Clamp Registry for Gemma 4 E2B (`gemma4a`).

Implements `PROJECTOR_TYPE_GEMMA4A` loading matching `llama.cpp` `tools/mtmd/clip.cpp`:
- Resolves `clip.audio.projector_type` (fallback `clip.projector_type`) == `"gemma4a"`.
- Hardcodes `norm_eps = 1e-6f` (matching `clip.cpp:2231-2233` workaround for upstream conversion bug).
- Binds subsampling Conv2D, 12 Conformer blocks, output projection, and `mm.a.*` embedder tensors.
- Preserves the upstream swapped `conv_norm` (pre-conv) / `norm_conv` (post-depthwise) mapping.
- Parses optional `ClippableLinear` `.input_min`, `.input_max`, `.output_min`, `.output_max` scalar tensors
  for every `.weight` tensor (supporting F32, F16, and BF16 scalar encodings).
"""

from std.collections import List
from std.memory import Pointer

from ..types import GGMLType, null_ptr
from ..gguf import (
    BytePtr,
    GGUFTensorInfo,
    GGUFContext,
    gguf_load_from_file,
    rd_u16,
    rd_f32,
)
from ..backend.isa import f16_to_f32, bf16_to_f32

comptime FloatPtr = Pointer[Float32, MutUntrackedOrigin]
comptime GEMMA4_AUDIO_FLT_MAX: Float32 = 3.402823466e+38
comptime GEMMA4_AUDIO_NORM_EPS: Float32 = 1e-6


# ─── ClippableLinear Clamp Descriptor ────────────────────────────────────────

struct Gemma4AudioClampInfo(Copyable, Movable):
    """ Per-weight input/output clamping bounds for `ClippableLinear` layers."""
    var inp_min: Float32
    var inp_max: Float32
    var out_min: Float32
    var out_max: Float32
    var has_inp_clamp: Bool
    var has_out_clamp: Bool

    def __init__(out self):
        """ Initialize unbounded clamping limits with clamping flags disabled."""
        self.inp_min = -GEMMA4_AUDIO_FLT_MAX
        self.inp_max = GEMMA4_AUDIO_FLT_MAX
        self.out_min = -GEMMA4_AUDIO_FLT_MAX
        self.out_max = GEMMA4_AUDIO_FLT_MAX
        self.has_inp_clamp = False
        self.has_out_clamp = False

    def is_active(self) -> Bool:
        """ Return True if either input or output clamping is enabled."""
        return self.has_inp_clamp or self.has_out_clamp


# ─── GGUF Tensor Handle ──────────────────────────────────────────────────────

struct Gemma4AudioTensor(Copyable, Movable):
    """ Non-owning descriptor for a tensor mapped inside `Gemma4AudioMmproj.gguf`."""
    var ptr: BytePtr
    var dtype: UInt32
    var ne0: Int
    var ne1: Int
    var ne2: Int
    var ne3: Int
    var n_dims: Int
    var clamp: Gemma4AudioClampInfo

    def __init__(out self):
        """ Initialize an empty null tensor descriptor."""
        self.ptr = null_ptr[UInt8]()
        self.dtype = GGMLType.F32
        self.ne0 = 0
        self.ne1 = 0
        self.ne2 = 0
        self.ne3 = 0
        self.n_dims = 0
        self.clamp = Gemma4AudioClampInfo()

    def is_present(self) -> Bool:
        """ Return True when the tensor points to mapped weight data."""
        return Int(self.ptr) != 0

    def as_f32_ptr(self) -> FloatPtr:
        """ Return the tensor data pointer bitcast to `FloatPtr`."""
        return self.ptr.unsafe_bitcast[Float32]()


# ─── Configuration & Layer Weights ───────────────────────────────────────────

struct Gemma4AudioConfig(Copyable, Movable):
    """ Configuration for the Gemma 4 E2B (`gemma4a`) USM Conformer audio encoder."""
    var projector_type: String
    var has_audio_encoder: Bool
    var n_embd: Int
    var n_ff: Int
    var n_layers: Int
    var n_heads: Int
    var head_dim: Int
    var n_mel_bins: Int
    var proj_dim: Int
    var norm_eps: Float32
    var chunk_size: Int
    var context_left: Int
    var attn_logit_cap: Float32
    var conv_kernel_size: Int
    var residual_weight: Float32

    def __init__(out self):
        """ Initialize default Gemma 4 E2B Conformer encoder configuration."""
        self.projector_type = "gemma4a"
        self.has_audio_encoder = True
        self.n_embd = 1024
        self.n_ff = 4096
        self.n_layers = 12
        self.n_heads = 8
        self.head_dim = 128
        self.n_mel_bins = 128
        self.proj_dim = 1536
        self.norm_eps = GEMMA4_AUDIO_NORM_EPS
        self.chunk_size = 12
        self.context_left = 13
        self.attn_logit_cap = 50.0
        self.conv_kernel_size = 5
        self.residual_weight = 0.5


struct Gemma4AudioLayerWeights(Copyable, Movable):
    """ Weights for a single Gemma 4 (`gemma4a`) Conformer block (`a.blk.{il}.*`)."""
    # FFN 1 (half-step)
    var ff_norm_w: Gemma4AudioTensor
    var ff_up_w: Gemma4AudioTensor
    var ff_up_b: Gemma4AudioTensor
    var ff_down_w: Gemma4AudioTensor
    var ff_down_b: Gemma4AudioTensor
    var ff_post_norm_w: Gemma4AudioTensor

    # Chunked local self-attention with RPE
    var attn_pre_norm_w: Gemma4AudioTensor
    var q_w: Gemma4AudioTensor
    var k_w: Gemma4AudioTensor
    var v_w: Gemma4AudioTensor
    var per_dim_scale_w: Gemma4AudioTensor
    var per_dim_k_scale_w: Gemma4AudioTensor
    var attn_k_rel_w: Gemma4AudioTensor
    var o_w: Gemma4AudioTensor
    var o_b: Gemma4AudioTensor
    var attn_post_norm_w: Gemma4AudioTensor

    # Causal depthwise convolution module (note swapped conv_norm / norm_conv in GGUF)
    var norm_conv_w: Gemma4AudioTensor
    var norm_conv_b: Gemma4AudioTensor
    var conv_pw1_w: Gemma4AudioTensor
    var conv_pw1_b: Gemma4AudioTensor
    var conv_dw_w: Gemma4AudioTensor
    var conv_dw_b: Gemma4AudioTensor
    var conv_norm_w: Gemma4AudioTensor
    var conv_norm_b: Gemma4AudioTensor
    var conv_pw2_w: Gemma4AudioTensor
    var conv_pw2_b: Gemma4AudioTensor

    # FFN 2 (half-step)
    var ff_norm_1_w: Gemma4AudioTensor
    var ff_up_1_w: Gemma4AudioTensor
    var ff_up_1_b: Gemma4AudioTensor
    var ff_down_1_w: Gemma4AudioTensor
    var ff_down_1_b: Gemma4AudioTensor
    var ff_post_norm_1_w: Gemma4AudioTensor

    # Block output norm
    var ln_2_w: Gemma4AudioTensor

    def __init__(out self):
        """ Initialize an empty Conformer block weight set."""
        self.ff_norm_w = Gemma4AudioTensor()
        self.ff_up_w = Gemma4AudioTensor()
        self.ff_up_b = Gemma4AudioTensor()
        self.ff_down_w = Gemma4AudioTensor()
        self.ff_down_b = Gemma4AudioTensor()
        self.ff_post_norm_w = Gemma4AudioTensor()
        self.attn_pre_norm_w = Gemma4AudioTensor()
        self.q_w = Gemma4AudioTensor()
        self.k_w = Gemma4AudioTensor()
        self.v_w = Gemma4AudioTensor()
        self.per_dim_scale_w = Gemma4AudioTensor()
        self.per_dim_k_scale_w = Gemma4AudioTensor()
        self.attn_k_rel_w = Gemma4AudioTensor()
        self.o_w = Gemma4AudioTensor()
        self.o_b = Gemma4AudioTensor()
        self.attn_post_norm_w = Gemma4AudioTensor()
        self.norm_conv_w = Gemma4AudioTensor()
        self.norm_conv_b = Gemma4AudioTensor()
        self.conv_pw1_w = Gemma4AudioTensor()
        self.conv_pw1_b = Gemma4AudioTensor()
        self.conv_dw_w = Gemma4AudioTensor()
        self.conv_dw_b = Gemma4AudioTensor()
        self.conv_norm_w = Gemma4AudioTensor()
        self.conv_norm_b = Gemma4AudioTensor()
        self.conv_pw2_w = Gemma4AudioTensor()
        self.conv_pw2_b = Gemma4AudioTensor()
        self.ff_norm_1_w = Gemma4AudioTensor()
        self.ff_up_1_w = Gemma4AudioTensor()
        self.ff_up_1_b = Gemma4AudioTensor()
        self.ff_down_1_w = Gemma4AudioTensor()
        self.ff_down_1_b = Gemma4AudioTensor()
        self.ff_post_norm_1_w = Gemma4AudioTensor()
        self.ln_2_w = Gemma4AudioTensor()


struct Gemma4AudioMmproj(Movable):
    """ Loaded `gemma4a` multimodal audio projector GGUF context and bound tensors."""
    var gguf: GGUFContext
    var config: Gemma4AudioConfig

    # 2x stride-2 Conv2D subsampling frontend
    var sscp_conv_w0: Gemma4AudioTensor
    var sscp_conv_b0: Gemma4AudioTensor
    var sscp_norm_w0: Gemma4AudioTensor
    var sscp_conv_w1: Gemma4AudioTensor
    var sscp_conv_b1: Gemma4AudioTensor
    var sscp_norm_w1: Gemma4AudioTensor
    var sscp_inp_proj_w: Gemma4AudioTensor
    var sscp_inp_proj_b: Gemma4AudioTensor

    # 12 Conformer layers
    var layers: List[Gemma4AudioLayerWeights]

    # Output projection & multimodal embedder
    var audio_out_proj_w: Gemma4AudioTensor
    var audio_out_proj_b: Gemma4AudioTensor
    var mm_soft_emb_norm_w: Gemma4AudioTensor
    var mm_input_proj_w: Gemma4AudioTensor

    var clamp_count: Int

    def __init__(out self, var gguf: GGUFContext, var config: Gemma4AudioConfig):
        """ Initialize an audio projector container taking ownership of `gguf` and `config`."""
        self.gguf = gguf^
        self.config = config^
        self.sscp_conv_w0 = Gemma4AudioTensor()
        self.sscp_conv_b0 = Gemma4AudioTensor()
        self.sscp_norm_w0 = Gemma4AudioTensor()
        self.sscp_conv_w1 = Gemma4AudioTensor()
        self.sscp_conv_b1 = Gemma4AudioTensor()
        self.sscp_norm_w1 = Gemma4AudioTensor()
        self.sscp_inp_proj_w = Gemma4AudioTensor()
        self.sscp_inp_proj_b = Gemma4AudioTensor()
        self.layers = List[Gemma4AudioLayerWeights]()
        self.audio_out_proj_w = Gemma4AudioTensor()
        self.audio_out_proj_b = Gemma4AudioTensor()
        self.mm_soft_emb_norm_w = Gemma4AudioTensor()
        self.mm_input_proj_w = Gemma4AudioTensor()
        self.clamp_count = 0

    def free(mut self):
        """ Release the underlying mmproj GGUF memory mapping."""
        self.gguf.free()


# ─── Internal Scalar & Tensor Binding Helpers ────────────────────────────────

struct _ScalarReadResult(Copyable, Movable):
    """ Result of reading an optional 1-element scalar tensor from GGUF."""
    var value: Float32
    var found: Bool

    def __init__(out self, value: Float32, found: Bool):
        """ Store scalar value and whether the tensor was found in GGUF."""
        self.value = value
        self.found = found


def _read_gguf_scalar_f32(
        gguf: GGUFContext,
        name: String,
        default_val: Float32,
    ) raises -> _ScalarReadResult:
    """ Read a 1-element F32/F16/BF16 scalar tensor from `gguf`, returning `default_val` if missing."""
    if not gguf.has_tensor(name):
        return _ScalarReadResult(default_val, False)

    var info = gguf.get_tensor(name)
    if info.n_elements != 1:
        raise Error(
            "Expected scalar tensor '"
            + name
            + "' with 1 element, got "
            + String(info.n_elements)
        )

    if info.dtype == GGMLType.F32:
        return _ScalarReadResult(rd_f32(info.data_ptr, 0), True)
    elif info.dtype == GGMLType.F16:
        return _ScalarReadResult(f16_to_f32(rd_u16(info.data_ptr, 0)), True)
    elif info.dtype == GGMLType.BF16:
        return _ScalarReadResult(bf16_to_f32(rd_u16(info.data_ptr, 0)), True)

    raise Error(
        "Unsupported dtype (" + String(info.dtype) + ") for scalar tensor: " + name
    )


def _load_clamp_info(gguf: GGUFContext, weight_name: String) raises -> Gemma4AudioClampInfo:
    """ Load optional input/output min/max clamping bounds associated with `weight_name`."""
    var clamp = Gemma4AudioClampInfo()
    if not weight_name.endswith(".weight"):
        return clamp^

    var blen = weight_name.byte_length()
    var prefix = String(weight_name[byte=0 : blen - 7])

    var r_inp_min = _read_gguf_scalar_f32(gguf, prefix + ".input_min", -GEMMA4_AUDIO_FLT_MAX)
    var r_inp_max = _read_gguf_scalar_f32(gguf, prefix + ".input_max", GEMMA4_AUDIO_FLT_MAX)
    var r_out_min = _read_gguf_scalar_f32(gguf, prefix + ".output_min", -GEMMA4_AUDIO_FLT_MAX)
    var r_out_max = _read_gguf_scalar_f32(gguf, prefix + ".output_max", GEMMA4_AUDIO_FLT_MAX)

    clamp.inp_min = r_inp_min.value
    clamp.inp_max = r_inp_max.value
    clamp.out_min = r_out_min.value
    clamp.out_max = r_out_max.value
    clamp.has_inp_clamp = r_inp_min.found or r_inp_max.found
    clamp.has_out_clamp = r_out_min.found or r_out_max.found
    return clamp^


def _bind_tensor(
        gguf: GGUFContext,
        name: String,
        required: Bool,
        load_clamp: Bool,
        mut clamp_count: Int,
    ) raises -> Gemma4AudioTensor:
    """ Bind tensor `name` from `gguf` with optional `ClippableLinear` clamping bounds."""
    if not gguf.has_tensor(name):
        if required:
            raise Error("Missing required gemma4a mmproj tensor: " + name)
        return Gemma4AudioTensor()

    var info = gguf.get_tensor(name)
    var t = Gemma4AudioTensor()
    t.ptr = info.data_ptr
    t.dtype = info.dtype
    t.n_dims = info.n_dims
    if info.n_dims >= 1:
        t.ne0 = Int(info.dims[0])
    if info.n_dims >= 2:
        t.ne1 = Int(info.dims[1])
    if info.n_dims >= 3:
        t.ne2 = Int(info.dims[2])
    if info.n_dims >= 4:
        t.ne3 = Int(info.dims[3])

    if load_clamp and name.endswith(".weight"):
        t.clamp = _load_clamp_info(gguf, name)
        if t.clamp.is_active():
            clamp_count += 1

    return t^


# ─── Public mmproj GGUF Loader ───────────────────────────────────────────────

def gemma4_audio_load_mmproj(
        path: String,
        use_mmap: Bool = True,
    ) raises -> Gemma4AudioMmproj:
    """ Load a `gemma4a` multimodal projector (`mmproj`) GGUF file in pure Mojo."""
    var gguf = gguf_load_from_file(path, use_mmap)

    var proj_type = gguf.get_string("clip.audio.projector_type", "")
    if proj_type == "":
        proj_type = gguf.get_string("clip.projector_type", "")
    if proj_type != "gemma4a":
        gguf.free()
        raise Error(
            "Expected gemma4a projector type in mmproj GGUF, got '"
            + proj_type
            + "' ("
            + path
            + ")"
        )

    var cfg = Gemma4AudioConfig()
    cfg.projector_type = proj_type
    cfg.has_audio_encoder = gguf.get_bool("clip.has_audio_encoder", True)
    cfg.n_embd = gguf.get_int("clip.audio.embedding_length", 1024)
    cfg.n_ff = gguf.get_int("clip.audio.feed_forward_length", cfg.n_embd * 4)
    cfg.n_layers = gguf.get_int("clip.audio.block_count", 12)
    cfg.n_heads = gguf.get_int("clip.audio.attention.head_count", 8)
    var explicit_head_dim = gguf.get_int("clip.audio.attention.head_dim", 0)
    if explicit_head_dim > 0:
        cfg.head_dim = explicit_head_dim
    elif cfg.n_heads > 0:
        cfg.head_dim = cfg.n_embd // cfg.n_heads
    cfg.n_mel_bins = gguf.get_int("clip.audio.num_mel_bins", 128)
    cfg.proj_dim = gguf.get_int("clip.audio.projection_dim", 0)
    # Upstream clip.cpp:2231-2233 hardcodes eps=1e-6 for gemma4a to avoid buggy GGUF metadata
    cfg.norm_eps = GEMMA4_AUDIO_NORM_EPS

    if cfg.n_layers <= 0:
        gguf.free()
        raise Error("Invalid gemma4a block_count: " + String(cfg.n_layers))

    var mm = Gemma4AudioMmproj(gguf^, cfg^)
    var clamp_count = 0

    try:
        # 1. Subsampling Conv2D frontend + input projection
        mm.sscp_conv_w0 = _bind_tensor(mm.gguf, "a.conv1d.0.weight", True, False, clamp_count)
        mm.sscp_conv_b0 = _bind_tensor(mm.gguf, "a.conv1d.0.bias", False, False, clamp_count)
        mm.sscp_norm_w0 = _bind_tensor(mm.gguf, "a.conv1d.0.norm.weight", False, False, clamp_count)

        mm.sscp_conv_w1 = _bind_tensor(mm.gguf, "a.conv1d.1.weight", True, False, clamp_count)
        mm.sscp_conv_b1 = _bind_tensor(mm.gguf, "a.conv1d.1.bias", False, False, clamp_count)
        mm.sscp_norm_w1 = _bind_tensor(mm.gguf, "a.conv1d.1.norm.weight", False, False, clamp_count)

        mm.sscp_inp_proj_w = _bind_tensor(mm.gguf, "a.input_projection.weight", True, True, clamp_count)
        mm.sscp_inp_proj_b = _bind_tensor(mm.gguf, "a.input_projection.bias", False, False, clamp_count)

        # 2. Output projection & multimodal embedder
        mm.audio_out_proj_w = _bind_tensor(mm.gguf, "a.pre_encode.out.weight", False, True, clamp_count)
        mm.audio_out_proj_b = _bind_tensor(mm.gguf, "a.pre_encode.out.bias", False, False, clamp_count)
        mm.mm_soft_emb_norm_w = _bind_tensor(mm.gguf, "mm.a.soft_emb_norm.weight", False, False, clamp_count)
        mm.mm_input_proj_w = _bind_tensor(mm.gguf, "mm.a.input_projection.weight", False, True, clamp_count)

        if mm.config.proj_dim <= 0:
            if mm.mm_input_proj_w.is_present() and mm.mm_input_proj_w.ne1 > 0:
                mm.config.proj_dim = mm.mm_input_proj_w.ne1
            elif mm.audio_out_proj_w.is_present() and mm.audio_out_proj_w.ne1 > 0:
                mm.config.proj_dim = mm.audio_out_proj_w.ne1
            else:
                mm.config.proj_dim = 1536

        # 3. 12 Conformer layers
        mm.layers.reserve(mm.config.n_layers)
        for il in range(mm.config.n_layers):
            var p = "a.blk." + String(il) + "."
            var layer = Gemma4AudioLayerWeights()

            # FFN 1 (half-step)
            layer.ff_norm_w = _bind_tensor(mm.gguf, p + "ffn_norm.weight", True, False, clamp_count)
            layer.ff_up_w = _bind_tensor(mm.gguf, p + "ffn_up.weight", True, True, clamp_count)
            layer.ff_up_b = _bind_tensor(mm.gguf, p + "ffn_up.bias", False, False, clamp_count)
            layer.ff_down_w = _bind_tensor(mm.gguf, p + "ffn_down.weight", True, True, clamp_count)
            layer.ff_down_b = _bind_tensor(mm.gguf, p + "ffn_down.bias", False, False, clamp_count)
            layer.ff_post_norm_w = _bind_tensor(mm.gguf, p + "ffn_post_norm.weight", False, False, clamp_count)

            # Chunked local self-attention
            layer.attn_pre_norm_w = _bind_tensor(mm.gguf, p + "attn_pre_norm.weight", False, False, clamp_count)
            if not layer.attn_pre_norm_w.is_present():
                layer.attn_pre_norm_w = _bind_tensor(mm.gguf, p + "ln1.weight", False, False, clamp_count)

            layer.q_w = _bind_tensor(mm.gguf, p + "attn_q.weight", True, True, clamp_count)
            layer.k_w = _bind_tensor(mm.gguf, p + "attn_k.weight", True, True, clamp_count)
            layer.v_w = _bind_tensor(mm.gguf, p + "attn_v.weight", True, True, clamp_count)
            layer.per_dim_scale_w = _bind_tensor(mm.gguf, p + "per_dim_scale.weight", False, False, clamp_count)
            layer.per_dim_k_scale_w = _bind_tensor(mm.gguf, p + "per_dim_k_scale.weight", False, False, clamp_count)
            layer.attn_k_rel_w = _bind_tensor(mm.gguf, p + "attn_k_rel.weight", False, True, clamp_count)
            layer.o_w = _bind_tensor(mm.gguf, p + "attn_out.weight", True, True, clamp_count)
            layer.o_b = _bind_tensor(mm.gguf, p + "attn_out.bias", False, False, clamp_count)
            layer.attn_post_norm_w = _bind_tensor(mm.gguf, p + "attn_post_norm.weight", False, False, clamp_count)

            # Convolution module (swapped conv_norm / norm_conv in GGUF per clip.cpp:3664-3673)
            layer.norm_conv_w = _bind_tensor(mm.gguf, p + "conv_norm.weight", False, False, clamp_count)
            layer.norm_conv_b = _bind_tensor(mm.gguf, p + "conv_norm.bias", False, False, clamp_count)
            layer.conv_pw1_w = _bind_tensor(mm.gguf, p + "conv_pw1.weight", True, True, clamp_count)
            layer.conv_pw1_b = _bind_tensor(mm.gguf, p + "conv_pw1.bias", False, False, clamp_count)
            layer.conv_dw_w = _bind_tensor(mm.gguf, p + "conv_dw.weight", True, False, clamp_count)
            layer.conv_dw_b = _bind_tensor(mm.gguf, p + "conv_dw.bias", False, False, clamp_count)
            layer.conv_norm_w = _bind_tensor(mm.gguf, p + "norm_conv.weight", False, False, clamp_count)
            layer.conv_norm_b = _bind_tensor(mm.gguf, p + "norm_conv.bias", False, False, clamp_count)
            layer.conv_pw2_w = _bind_tensor(mm.gguf, p + "conv_pw2.weight", True, True, clamp_count)
            layer.conv_pw2_b = _bind_tensor(mm.gguf, p + "conv_pw2.bias", False, False, clamp_count)

            # FFN 2 (half-step)
            layer.ff_norm_1_w = _bind_tensor(mm.gguf, p + "ffn_norm_1.weight", True, False, clamp_count)
            layer.ff_up_1_w = _bind_tensor(mm.gguf, p + "ffn_up_1.weight", True, True, clamp_count)
            layer.ff_up_1_b = _bind_tensor(mm.gguf, p + "ffn_up_1.bias", False, False, clamp_count)
            layer.ff_down_1_w = _bind_tensor(mm.gguf, p + "ffn_down_1.weight", True, True, clamp_count)
            layer.ff_down_1_b = _bind_tensor(mm.gguf, p + "ffn_down_1.bias", False, False, clamp_count)
            layer.ff_post_norm_1_w = _bind_tensor(mm.gguf, p + "ffn_post_norm_1.weight", False, False, clamp_count)

            # Block output norm
            layer.ln_2_w = _bind_tensor(mm.gguf, p + "ln2.weight", False, False, clamp_count)

            mm.layers.append(layer^)
    except e:
        mm.free()
        raise e^

    mm.clamp_count = clamp_count
    return mm^

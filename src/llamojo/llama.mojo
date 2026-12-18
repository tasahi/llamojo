""" Public llama.h-compatible API for llamojo.\n
Phases 1-3 complete implementation:
  - llama_backend_init / llama_backend_free / llama_print_system_info
  - llama_model_default_params / llama_context_default_params / llama_model_quantize_default_params
  - llama_model_load_from_file / llama_model_free
  - llama_init_from_model / llama_free (Context lifecycle & activation workspace)
  - llama_batch_init / llama_batch_get_one / llama_batch_free
  - llama_decode / llama_encode (Multi-layer transformer decode engine)
  - llama_get_logits / llama_get_logits_ith / llama_get_embeddings
  - llama_kv_cache_clear / llama_kv_cache_seq_*
  - Model metadata and architecture reflection API
"""

from std.collections import List
from std.memory import Pointer, unsafe_memset_zero, unsafe_memcpy
from std.memory.alloc import unsafe_alloc
from std.sys.info import num_performance_cores, num_logical_cores, size_of
from std import time
from std.math import exp, log
from max.algorithm import parallelize

from .types import (
    GGMLType,
    ggml_type_name,
    ggml_block_size,
    ggml_type_size,
    llama_token,
    llama_pos,
    llama_seq_id,
    llama_split_mode,
    llama_rope_scaling_type,
    llama_model_params,
    llama_context_params,
    llama_model_quantize_params,
    llama_batch,
    llama_token_data,
    llama_token_data_array,
    ModelConfig,
    null_ptr,
)
from .gguf import (
    BytePtr,
    GGUFValue,
    GGUFTensorInfo,
    GGUFContext,
    GGUFValueType,
    gguf_load_from_file,
)
from .kv_cache import LlamaKVCache, LlamaKVCell
from .lora import llama_lora_adapter, compute_lora_delta
from .backend import (
    simd_info,
    isa_info,
    SIMD_WIDTH,
    LlamaWorkerPool,
    LlamaPoolSharedPtr,
    llama_barrier,
    chunk_start,
    chunk_end,
    LayerWeights,
    forward_layer_dense,
    dense_batch_supported,
    forward_dense_batch,
    lm_head_batch,
    DENSE_UBATCH,
    forward_gemma4_single_token,
    forward_gemma4_single_embd,
    is_gemma4_swa_layer,
    gemma4_kv_stride,
    apply_logit_softcapping,
    rms_norm,
    dot_quant_row,
    gemv_quant,
    dequantize_row,
    f16_to_f32,
)

comptime FloatPtr = Pointer[Float32, MutUntrackedOrigin]

# ─── Model & Context Handles (matching llama.h) ──────────────────────────────

struct llama_model(Movable):
    """ Internal representation of a loaded GGUF model (`struct llama_model`)."""
    var gguf: GGUFContext
    var config: ModelConfig
    var params: llama_model_params
    var vocab_tokens: List[String]
    var vocab_scores: List[Float32]
    var vocab_types: List[Int32]
    var bos_token_id: llama_token
    var eos_token_id: llama_token
    var eot_token_id: llama_token
    var pad_token_id: llama_token
    var n_params: UInt64
    var total_bytes: UInt64
    var token_embd: BytePtr
    var token_embd_type: UInt32
    var output_norm: FloatPtr
    var output_weight: BytePtr
    var output_weight_type: UInt32
    var layers: List[LayerWeights]

    # Gemma 4 global per-layer embedding tensors
    var per_layer_token_embd: BytePtr
    var per_layer_token_embd_type: UInt32
    var per_layer_model_proj: BytePtr
    var per_layer_model_proj_type: UInt32
    var per_layer_proj_norm: FloatPtr

    def __init__( out self,
            var gguf: GGUFContext,
            var config: ModelConfig,
            params: llama_model_params,
        ):
        """ Construct a `llama_model` by binding vocabulary, layers, and Gemma 4 weights from `gguf`."""
        self.vocab_tokens = List[String]()
        self.vocab_scores = List[Float32]()
        self.vocab_types = List[Int32]()

        var tok_opt = gguf.metadata.find("tokenizer.ggml.tokens")
        if tok_opt:
            self.vocab_tokens = tok_opt.value().str_arr.copy()

        var score_opt = gguf.metadata.find("tokenizer.ggml.scores")
        if score_opt:
            self.vocab_scores = score_opt.value().float_arr.copy()

        var type_opt = gguf.metadata.find("tokenizer.ggml.token_type")
        if type_opt:
            var t_arr = type_opt.value().int_arr.copy()
            for i in range(len(t_arr)):
                self.vocab_types.append(Int32(t_arr[i]))

        self.bos_token_id = Int32(gguf.get_int("tokenizer.ggml.bos_token_id", 1))
        self.eos_token_id = Int32(gguf.get_int("tokenizer.ggml.eos_token_id", 2))
        self.eot_token_id = Int32(gguf.get_int("tokenizer.ggml.eot_token_id", -1))
        self.pad_token_id = Int32(gguf.get_int("tokenizer.ggml.padding_token_id", -1))
        self.n_params = gguf.total_parameters()
        self.total_bytes = gguf.total_tensor_bytes()

        # Bind embeddings and output head
        self.token_embd = gguf.get_tensor_ptr("token_embd.weight")
        self.token_embd_type = GGMLType.F32
        if gguf.has_tensor("token_embd.weight"):
            try:
                self.token_embd_type = gguf.get_tensor("token_embd.weight").dtype
            except:
                pass

        self.output_norm = gguf.get_tensor_ptr("output_norm.weight").unsafe_bitcast[Float32]()
        if Int(self.output_norm) == 0:
            self.output_norm = gguf.get_tensor_ptr("blk.0.attn_norm.weight").unsafe_bitcast[Float32]()

        self.output_weight = gguf.get_tensor_ptr("output.weight")
        self.output_weight_type = GGMLType.F32
        if gguf.has_tensor("output.weight"):
            try:
                self.output_weight_type = gguf.get_tensor("output.weight").dtype
            except:
                pass
        elif Int(self.output_weight) == 0:
            self.output_weight = self.token_embd
            self.output_weight_type = self.token_embd_type

        # Bind Gemma 4 per-layer embedding tensors
        self.per_layer_token_embd = gguf.get_tensor_ptr("per_layer_token_embd.weight")
        self.per_layer_token_embd_type = GGMLType.F32
        if gguf.has_tensor("per_layer_token_embd.weight"):
            try:
                self.per_layer_token_embd_type = gguf.get_tensor("per_layer_token_embd.weight").dtype
            except:
                pass

        self.per_layer_model_proj = gguf.get_tensor_ptr("per_layer_model_proj.weight")
        self.per_layer_model_proj_type = GGMLType.F32
        if gguf.has_tensor("per_layer_model_proj.weight"):
            try:
                self.per_layer_model_proj_type = gguf.get_tensor("per_layer_model_proj.weight").dtype
            except:
                pass

        self.per_layer_proj_norm = gguf.get_tensor_ptr("per_layer_proj_norm.weight").unsafe_bitcast[Float32]()

        # Populate per-layer weight descriptors
        self.layers = List[LayerWeights]()
        for l in range(config.n_layers):
            var lw = LayerWeights()
            var pfx = "blk." + String(l) + "."
            lw.attn_norm = gguf.get_tensor_ptr(pfx + "attn_norm.weight").unsafe_bitcast[Float32]()
            lw.ffn_norm = gguf.get_tensor_ptr(pfx + "ffn_norm.weight").unsafe_bitcast[Float32]()
            lw.wq = gguf.get_tensor_ptr(pfx + "attn_q.weight")
            lw.wk = gguf.get_tensor_ptr(pfx + "attn_k.weight")
            lw.wv = gguf.get_tensor_ptr(pfx + "attn_v.weight")
            lw.wo = gguf.get_tensor_ptr(pfx + "attn_output.weight")
            lw.w_gate = gguf.get_tensor_ptr(pfx + "ffn_gate.weight")
            lw.w_up = gguf.get_tensor_ptr(pfx + "ffn_up.weight")
            lw.w_down = gguf.get_tensor_ptr(pfx + "ffn_down.weight")

            # Gemma 4 per-layer norms, scales, and PLE projections
            lw.attn_q_norm = gguf.get_tensor_ptr(pfx + "attn_q_norm.weight").unsafe_bitcast[Float32]()
            lw.attn_k_norm = gguf.get_tensor_ptr(pfx + "attn_k_norm.weight").unsafe_bitcast[Float32]()
            lw.post_attention_norm = gguf.get_tensor_ptr(pfx + "post_attention_norm.weight").unsafe_bitcast[Float32]()
            lw.post_ffw_norm = gguf.get_tensor_ptr(pfx + "post_ffw_norm.weight").unsafe_bitcast[Float32]()
            lw.inp_gate = gguf.get_tensor_ptr(pfx + "inp_gate.weight")
            lw.proj = gguf.get_tensor_ptr(pfx + "proj.weight")
            lw.post_norm = gguf.get_tensor_ptr(pfx + "post_norm.weight").unsafe_bitcast[Float32]()

            var scale_ptr = gguf.get_tensor_ptr(pfx + "layer_output_scale.weight")
            if Int(scale_ptr) != 0:
                lw.layer_output_scale = scale_ptr.unsafe_bitcast[Float32]()[unsafe_offset=0]
            else:
                lw.layer_output_scale = 1.0

            if gguf.has_tensor(pfx + "inp_gate.weight"):
                try:
                    lw.dtype_inp_gate = gguf.get_tensor(pfx + "inp_gate.weight").dtype
                except:
                    pass
            if gguf.has_tensor(pfx + "proj.weight"):
                try:
                    lw.dtype_proj = gguf.get_tensor(pfx + "proj.weight").dtype
                except:
                    pass

            # MoE Router and Expert Weight Ingestion
            var router_ptr = gguf.get_tensor_ptr(pfx + "ffn_gate_inp.weight")
            if Int(router_ptr) != 0:
                lw.is_moe = True
                lw.w_router = router_ptr.unsafe_bitcast[Float32]()
                lw.n_experts = config.n_experts if config.n_experts > 0 else 8
                lw.n_experts_used = config.n_experts_used if config.n_experts_used > 0 else 2
                var g_arr = unsafe_alloc[BytePtr](lw.n_experts)
                var u_arr = unsafe_alloc[BytePtr](lw.n_experts)
                var d_arr = unsafe_alloc[BytePtr](lw.n_experts)
                for e in range(lw.n_experts):
                    var exp_pfx = pfx + "ffn_gate." + String(e) + ".weight"
                    g_arr[unsafe_offset=e] = gguf.get_tensor_ptr(exp_pfx)
                    var up_pfx = pfx + "ffn_up." + String(e) + ".weight"
                    u_arr[unsafe_offset=e] = gguf.get_tensor_ptr(up_pfx)
                    var down_pfx = pfx + "ffn_down." + String(e) + ".weight"
                    d_arr[unsafe_offset=e] = gguf.get_tensor_ptr(down_pfx)
                lw.exp_gates_ptr = g_arr
                lw.exp_ups_ptr = u_arr
                lw.exp_downs_ptr = d_arr

            lw.dtype = config.quant_type
            if gguf.has_tensor(pfx + "attn_q.weight"):
                try:
                    lw.dtype = gguf.get_tensor(pfx + "attn_q.weight").dtype
                except:
                    pass
            lw.dtype_q = lw.dtype
            lw.dtype_k = lw.dtype
            lw.dtype_v = lw.dtype
            lw.dtype_o = lw.dtype
            lw.dtype_gate = lw.dtype
            lw.dtype_up = lw.dtype
            lw.dtype_down = lw.dtype

            if gguf.has_tensor(pfx + "attn_k.weight"):
                try:
                    lw.dtype_k = gguf.get_tensor(pfx + "attn_k.weight").dtype
                except:
                    pass
            if gguf.has_tensor(pfx + "attn_v.weight"):
                try:
                    lw.dtype_v = gguf.get_tensor(pfx + "attn_v.weight").dtype
                except:
                    pass
            if gguf.has_tensor(pfx + "attn_output.weight"):
                try:
                    lw.dtype_o = gguf.get_tensor(pfx + "attn_output.weight").dtype
                except:
                    pass
            if gguf.has_tensor(pfx + "ffn_gate.weight"):
                try:
                    lw.dtype_gate = gguf.get_tensor(pfx + "ffn_gate.weight").dtype
                except:
                    pass
            if gguf.has_tensor(pfx + "ffn_up.weight"):
                try:
                    lw.dtype_up = gguf.get_tensor(pfx + "ffn_up.weight").dtype
                except:
                    pass
            if gguf.has_tensor(pfx + "ffn_down.weight"):
                try:
                    lw.dtype_down = gguf.get_tensor(pfx + "ffn_down.weight").dtype
                except:
                    pass
            self.layers.append(lw^)

        self.gguf = gguf^
        self.config = config^
        self.params = params

    def __init__( out self,
            var config: ModelConfig,
            token_embd: FloatPtr,
            output_norm: FloatPtr,
            output_weight: FloatPtr,
            var layers: List[LayerWeights],
            params: llama_model_params,
        ):
        """ Construct a non-owning `llama_model` bound directly to in-memory FP32 weight buffers."""
        self.gguf = GGUFContext()
        self.vocab_tokens = List[String]()
        self.vocab_scores = List[Float32]()
        self.vocab_types = List[Int32]()
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.eot_token_id = -1
        self.pad_token_id = -1
        self.n_params = 0
        self.total_bytes = 0

        self.token_embd = token_embd.unsafe_bitcast[UInt8]()
        self.token_embd_type = GGMLType.F32
        self.output_norm = output_norm
        if Int(output_weight) != 0:
            self.output_weight = output_weight.unsafe_bitcast[UInt8]()
        else:
            self.output_weight = self.token_embd
        self.output_weight_type = GGMLType.F32

        self.per_layer_token_embd = null_ptr[UInt8]()
        self.per_layer_token_embd_type = GGMLType.F32
        self.per_layer_model_proj = null_ptr[UInt8]()
        self.per_layer_model_proj_type = GGMLType.F32
        self.per_layer_proj_norm = null_ptr[Float32]()

        self.layers = layers^
        self.config = config^
        self.params = params

comptime llama_model_p = Pointer[llama_model, MutUntrackedOrigin]

def _gguf_layer_int(gguf: GGUFContext, key: String, l: Int, default: Int) -> Int:
    """ `key` as a per-layer array (`key[l]`) or a scalar shared by every layer."""
    var opt = gguf.metadata.find(key)
    if not opt:
        return default
    if opt.value().vtype == GGUFValueType.ARRAY:
        if l < len(opt.value().int_arr):
            return Int(opt.value().int_arr[l])
        return default
    return gguf.get_int(key, default)


def _gemma3_check_tensor(gguf: GGUFContext, name: String, d0: Int, d1: Int) raises:
    """ Raise unless tensor `name` exists with shape `[d0]` (`d1 == 0`) or `[d0, d1]` (GGUF order)."""
    if not gguf.has_tensor(name):
        raise Error("gemma3: missing tensor " + name)
    var t = gguf.get_tensor(name)
    var want_dims = 1 if d1 == 0 else 2
    var ok = Int(t.n_dims) == want_dims and Int(t.dims[0]) == d0
    if ok and want_dims == 2:
        ok = Int(t.dims[1]) == d1
    if not ok:
        var got = String(t.dims[0])
        if Int(t.n_dims) > 1:
            got += " x " + String(t.dims[1])
        var want = String(d0) if d1 == 0 else String(d0) + " x " + String(d1)
        raise Error("gemma3: " + name + " has shape " + got + ", expected " + want)


def gemma3_apply_layer_plan(mut model: llama_model) raises:
    """ Fill the per-layer plan (`LayerWeights.g4_*`) for Gemma 3 and check every tensor's shape.\n
    Gemma 3 layers all share one shape; they differ only in attention kind. With
    `attention.sliding_window` set, layer `l` is global when `(l + 1) % swa_period == 0`
    (llama.cpp `set_swa_pattern(6)`: layers 5, 11, 17 of 18) and slides otherwise; a per-layer
    `attention.sliding_window_pattern` array (non-zero = sliding) overrides that. Global layers use
    `rope.freq_base` (1e6) and sliding ones `rope_theta_swa` (1e4). Every layer writes its own KV.
    """
    ref gguf = model.gguf
    var cfg = model.config
    var d = cfg.hidden_dim
    var hd = cfg.head_dim
    var n_q = cfg.n_heads
    var n_kv = cfg.n_kv_heads
    var ffn = cfg.intermediate_dim
    if d <= 0 or hd <= 0 or n_q <= 0 or n_kv <= 0 or ffn <= 0 or cfg.n_layers <= 0:
        raise Error("gemma3: incomplete metadata (embedding_length, key_length, head_count[_kv], "
                    + "feed_forward_length, block_count)")
    if n_q % n_kv != 0:
        raise Error("gemma3: head_count " + String(n_q) + " is not a multiple of head_count_kv " + String(n_kv))
    var v_len = gguf.get_int("gemma3.attention.value_length", hd)
    if v_len != hd:
        raise Error("gemma3: value_length " + String(v_len) + " differs from key_length " + String(hd))
    if cfg.rope_freq_scale != 1.0 or cfg.rope_scaling_type != 0:
        raise Error("gemma3: RoPE scaling on the global layers (Gemma 3 4B and larger) is not implemented")
    if cfg.vocab_size <= 0:
        raise Error("gemma3: no tokenizer.ggml.tokens in the file")

    _gemma3_check_tensor(gguf, "token_embd.weight", d, cfg.vocab_size)
    _gemma3_check_tensor(gguf, "output_norm.weight", d, 0)
    if gguf.has_tensor("output.weight"):
        _gemma3_check_tensor(gguf, "output.weight", d, cfg.vocab_size)

    var pattern = gguf.metadata.find("gemma3.attention.sliding_window_pattern")
    var has_pattern = pattern and pattern.value().vtype == GGUFValueType.ARRAY
    if has_pattern and len(pattern.value().int_arr) < cfg.n_layers:
        raise Error("gemma3: sliding_window_pattern has fewer entries than block_count")

    for l in range(cfg.n_layers):
        var pfx = "blk." + String(l) + "."
        if gguf.has_tensor(pfx + "ffn_gate_inp.weight"):
            raise Error("gemma3: layer " + String(l) + " has expert blocks; Gemma 3 is dense")
        _gemma3_check_tensor(gguf, pfx + "attn_norm.weight", d, 0)
        _gemma3_check_tensor(gguf, pfx + "attn_q.weight", d, n_q * hd)
        _gemma3_check_tensor(gguf, pfx + "attn_k.weight", d, n_kv * hd)
        _gemma3_check_tensor(gguf, pfx + "attn_v.weight", d, n_kv * hd)
        _gemma3_check_tensor(gguf, pfx + "attn_q_norm.weight", hd, 0)
        _gemma3_check_tensor(gguf, pfx + "attn_k_norm.weight", hd, 0)
        _gemma3_check_tensor(gguf, pfx + "attn_output.weight", n_q * hd, d)
        _gemma3_check_tensor(gguf, pfx + "post_attention_norm.weight", d, 0)
        _gemma3_check_tensor(gguf, pfx + "ffn_norm.weight", d, 0)
        _gemma3_check_tensor(gguf, pfx + "ffn_gate.weight", d, ffn)
        _gemma3_check_tensor(gguf, pfx + "ffn_up.weight", d, ffn)
        _gemma3_check_tensor(gguf, pfx + "ffn_down.weight", ffn, d)
        _gemma3_check_tensor(gguf, pfx + "post_ffw_norm.weight", d, 0)

        ref lw = model.layers[l]
        if has_pattern:
            lw.g4_is_swa = pattern.value().int_arr[l] != 0
        else:
            lw.g4_is_swa = cfg.swa_period > 0 and (l + 1) % cfg.swa_period != 0
        lw.g4_n_heads = n_q
        lw.g4_n_kv_heads = n_kv
        lw.g4_head_dim = hd
        lw.g4_ffn_dim = ffn
        lw.g4_rope_theta = cfg.rope_theta_swa if lw.g4_is_swa else cfg.rope_theta
        lw.g4_n_rot = hd
        lw.g4_kv_layer = l


def gemma4_apply_layer_plan(mut model: llama_model) raises:
    """ Fill `LayerWeights.g4_*` from the GGUF so the Gemma 4 decoder has no size baked in.\n
    Keys (llama.cpp `LLM_ARCH_GEMMA4` naming): attention.sliding_window_pattern, head_count[_kv],
    key_length[_swa], feed_forward_length, rope.freq_base[_swa], rope.dimension_count[_swa],
    attention.shared_kv_layers, and the `rope_freqs` tensor (proportional RoPE of global layers).
    """
    ref cfg = model.config
    ref gguf = model.gguf
    var n_layers = cfg.n_layers
    var hd_global = gguf.get_int("gemma4.attention.key_length", cfg.head_dim)
    var hd_swa = gguf.get_int("gemma4.attention.key_length_swa", hd_global)
    var theta_global = gguf.get_float("gemma4.rope.freq_base", cfg.rope_theta)
    var theta_swa = gguf.get_float("gemma4.rope.freq_base_swa", theta_global)
    var rot_swa = min(gguf.get_int("gemma4.rope.dimension_count_swa", hd_swa), hd_swa)
    var rot_global = min(gguf.get_int("gemma4.rope.dimension_count", hd_global), hd_global)

    # Proportional RoPE: rope_freqs holds 1 for rotated pairs and a huge factor (frequency 0) for
    # the rest. Only that 1 / inf form reduces to "rotate the first n dims"; anything else is refused.
    if gguf.has_tensor("rope_freqs.weight"):
        var info = gguf.get_tensor("rope_freqs.weight")
        if info.dtype != GGMLType.F32:
            raise Error("gemma4: rope_freqs must be F32")
        var f = info.data_ptr.unsafe_bitcast[Float32]()
        var n_one = 0
        var tail = False
        for i in range(Int(info.n_elements)):
            var v = f[unsafe_offset=i]
            if v == 1.0 and not tail:
                n_one += 1
            elif v >= 1e20:
                tail = True
            else:
                raise Error("gemma4: unsupported rope_freqs factor " + String(v) + " at " + String(i)
                            + " (only 1 / inf proportional RoPE is implemented)")
        rot_global = min(rot_global, 2 * n_one)

    if rot_swa != hd_swa:
        raise Error("gemma4: partial RoPE on sliding-window layers (" + String(rot_swa) + " of "
                    + String(hd_swa) + " dims) is not implemented")

    var pattern = gguf.metadata.find("gemma4.attention.sliding_window_pattern")
    var has_pattern = pattern and pattern.value().vtype == GGUFValueType.ARRAY
    if has_pattern and len(pattern.value().int_arr) < n_layers:
        raise Error("gemma4: sliding_window_pattern has fewer entries than block_count")

    var n_shared = cfg.shared_kv_layers
    var n_layer_kv = n_layers - n_shared if (n_shared > 0 and n_shared < n_layers) else n_layers
    for l in range(n_layers):
        ref lw = model.layers[l]
        lw.g4_is_swa = (pattern.value().int_arr[l] != 0) if has_pattern else is_gemma4_swa_layer(l)
        lw.g4_n_heads = _gguf_layer_int(gguf, "gemma4.attention.head_count", l, cfg.n_heads)
        lw.g4_n_kv_heads = _gguf_layer_int(gguf, "gemma4.attention.head_count_kv", l, cfg.n_kv_heads)
        lw.g4_head_dim = hd_swa if lw.g4_is_swa else hd_global
        lw.g4_ffn_dim = _gguf_layer_int(gguf, "gemma4.feed_forward_length", l, cfg.intermediate_dim)
        lw.g4_rope_theta = theta_swa if lw.g4_is_swa else theta_global
        lw.g4_n_rot = rot_swa if lw.g4_is_swa else rot_global
        # Shared-KV layers read the last non-shared layer of the same attention kind
        # (llama.cpp: n_layer_kv_from_start - (is_swa ? 2 : 1) for the 4:1 pattern).
        lw.g4_kv_layer = l
        if l >= n_layer_kv:
            lw.g4_kv_layer = -1
            for j in range(n_layer_kv - 1, -1, -1):
                if model.layers[j].g4_is_swa == lw.g4_is_swa:
                    lw.g4_kv_layer = j
                    break
            if lw.g4_kv_layer < 0:
                raise Error("gemma4: shared layer " + String(l) + " has no earlier layer of the same kind")
        if lw.g4_n_heads <= 0 or lw.g4_n_kv_heads <= 0 or lw.g4_head_dim <= 0 or lw.g4_ffn_dim <= 0:
            raise Error("gemma4: incomplete shape for layer " + String(l))
        # Cross-check the metadata against the tensors actually stored.
        var pfx = "blk." + String(l) + "."
        if gguf.has_tensor(pfx + "ffn_gate_inp.weight"):
            raise Error("gemma4: MoE layers (expert blocks) are not implemented")
        if gguf.has_tensor(pfx + "attn_k.weight") and not gguf.has_tensor(pfx + "attn_v.weight"):
            raise Error("gemma4: layers without attn_v (attention_k_eq_v) are not implemented")
        if gguf.has_tensor(pfx + "attn_q.weight"):
            var q_rows = Int(gguf.get_tensor(pfx + "attn_q.weight").dims[1])
            if q_rows != lw.g4_n_heads * lw.g4_head_dim:
                raise Error("gemma4: layer " + String(l) + " attn_q has " + String(q_rows) + " rows, metadata says "
                            + String(lw.g4_n_heads) + " x " + String(lw.g4_head_dim))
        if gguf.has_tensor(pfx + "ffn_up.weight"):
            var f_rows = Int(gguf.get_tensor(pfx + "ffn_up.weight").dims[1])
            if f_rows != lw.g4_ffn_dim:
                raise Error("gemma4: layer " + String(l) + " ffn_up has " + String(f_rows) + " rows, metadata says "
                            + String(lw.g4_ffn_dim))


struct llama_context(Movable):
    """ Runtime execution context holding activations, KV cache, worker pool, and logits."""
    var model: llama_model_p
    var params: llama_context_params
    var kv_cache: LlamaKVCache
    var pool: LlamaWorkerPool
    var n_tokens: Int
    var max_ctx: Int
    var n_batch: Int
    var dim: Int
    var hidden_dim: Int
    var vocab_size: Int
    var x: FloatPtr
    var xb: FloatPtr
    var xb2: FloatPtr
    var hb: FloatPtr
    var hb2: FloatPtr
    var q: FloatPtr
    var k_buf: FloatPtr
    var v_buf: FloatPtr
    var att_buf: FloatPtr
    var logits: FloatPtr
    var embeddings: FloatPtr

    # Gemma 4 auxiliary PLE and gate/proj workspace buffers
    var ple_buf: FloatPtr
    var ple_tok_buf: FloatPtr
    var ple_proj_buf: FloatPtr
    var gate_buf: FloatPtr
    var proj_buf: FloatPtr

    var allocated: Bool

    def __init__(out self, model: llama_model_p, params: llama_context_params):
        """ Allocate KV cache, worker pool, and activation scratchpads for `model`."""
        self.model = model
        self.params = params
        var cfg = model[].config
        self.max_ctx = Int(params.n_ctx) if params.n_ctx > 0 else cfg.max_seq_len
        self.dim = cfg.hidden_dim
        self.hidden_dim = cfg.intermediate_dim
        self.vocab_size = cfg.vocab_size
        self.n_tokens = 0

        # Gemma 4: widest per-layer shapes (rows of the KV cache are padded to the widest layer)
        var kv_heads = cfg.n_kv_heads
        var kv_head_dim = cfg.head_dim
        var max_q_dim = max(self.dim, cfg.n_heads * cfg.head_dim)
        var max_ffn_dim = self.hidden_dim
        var max_heads = cfg.n_heads
        if cfg.arch == "gemma4":
            var kv_stride = gemma4_kv_stride(model[].layers.unsafe_ptr(), cfg.n_layers)
            kv_heads = 1
            kv_head_dim = kv_stride
            for l in range(cfg.n_layers):
                ref lw = model[].layers[l]
                max_q_dim = max(max_q_dim, lw.g4_n_heads * lw.g4_head_dim)
                max_ffn_dim = max(max_ffn_dim, lw.g4_ffn_dim)
                max_heads = max(max_heads, lw.g4_n_heads)

        # Initialize KV Cache (with shared KV layers support for architectures like Gemma 4)
        self.kv_cache = LlamaKVCache(
            max_ctx=self.max_ctx,
            n_layers=cfg.n_layers,
            n_kv_heads=kv_heads,
            head_dim=kv_head_dim,
            type_k=params.type_k,
            type_v=params.type_v,
            enable_paged=False,
            shared_kv_layers=cfg.shared_kv_layers,
        )

        # Initialize Persistent Spin-Barrier Worker Pool
        var n_threads = Int(params.n_threads) if params.n_threads > 0 else max(1, num_performance_cores())
        self.pool = LlamaWorkerPool(workers=n_threads, dim=self.dim)

        # Allocate contiguous activation workspace buffers
        self.x = unsafe_alloc[Float32](self.dim)
        self.xb = unsafe_alloc[Float32](max_q_dim)
        self.xb2 = unsafe_alloc[Float32](max_q_dim)
        self.hb = unsafe_alloc[Float32](max_ffn_dim)
        self.hb2 = unsafe_alloc[Float32](max_ffn_dim)
        self.q = unsafe_alloc[Float32](max_q_dim)
        self.k_buf = unsafe_alloc[Float32](max(cfg.n_kv_heads * cfg.head_dim, kv_heads * kv_head_dim))
        self.v_buf = unsafe_alloc[Float32](max(cfg.n_kv_heads * cfg.head_dim, kv_heads * kv_head_dim))
        self.att_buf = unsafe_alloc[Float32](max_heads * self.max_ctx)

        # Gemma 4 workspace buffer allocations
        var ple_dim = cfg.ple_dim if cfg.ple_dim > 0 else 256
        var ple_total = cfg.n_layers * ple_dim
        self.ple_buf = unsafe_alloc[Float32](ple_total)
        self.ple_tok_buf = unsafe_alloc[Float32](ple_total)
        self.ple_proj_buf = unsafe_alloc[Float32](ple_total)
        self.gate_buf = unsafe_alloc[Float32](ple_dim)
        self.proj_buf = unsafe_alloc[Float32](self.dim)

        var n_batch = Int(params.n_batch) if params.n_batch > 0 else 512
        self.n_batch = n_batch
        var logits_size = max(1, self.vocab_size) * n_batch
        self.logits = unsafe_alloc[Float32](logits_size)
        unsafe_memset_zero(self.logits, logits_size)

        if params.embeddings:
            self.embeddings = unsafe_alloc[Float32](self.dim * n_batch)
        else:
            self.embeddings = null_ptr[Float32]()

        self.allocated = True

    def deinit_storage(mut self):
        """ Release all context activation buffers, KV cache, and worker pool."""
        if self.allocated:
            self.x.unsafe_free()
            self.xb.unsafe_free()
            self.xb2.unsafe_free()
            self.hb.unsafe_free()
            self.hb2.unsafe_free()
            self.q.unsafe_free()
            self.k_buf.unsafe_free()
            self.v_buf.unsafe_free()
            self.att_buf.unsafe_free()
            self.ple_buf.unsafe_free()
            self.ple_tok_buf.unsafe_free()
            self.ple_proj_buf.unsafe_free()
            self.gate_buf.unsafe_free()
            self.proj_buf.unsafe_free()
            self.logits.unsafe_free()
            if Int(self.embeddings) != 0:
                self.embeddings.unsafe_free()
            self.kv_cache.deinit_storage()
            self.pool.free()
            self.allocated = False

comptime llama_context_p = Pointer[llama_context, MutUntrackedOrigin]

# ─── Backend Lifecycle & System Capabilities ─────────────────────────────────

def llama_backend_init():
    """ Initialize global CPU backend capabilities and SIMD width."""
    _ = SIMD_WIDTH
    _ = num_performance_cores()

def llama_backend_free():
    """ Release global backend resources (no-op on pure CPU)."""
    pass

def llama_numa_init(numa: Int32):
    """ Configure NUMA memory policy (no-op stub for `llama.h` parity)."""
    pass

@always_inline
def llama_time_us() -> Int64:
    """ Return current monotonic timestamp in microseconds."""
    return Int64(time.perf_counter_ns() // 1000)

@always_inline
def llama_max_devices() -> Int:
    """ Return number of available compute devices."""
    return 1

@always_inline
def llama_supports_mmap() -> Bool:
    """ Return True when POSIX mmap model loading is supported."""
    return True

@always_inline
def llama_supports_mlock() -> Bool:
    """ Return True when POSIX mlock memory pinning is supported."""
    return True

@always_inline
def llama_supports_gpu_offload() -> Bool:
    """ Return False on pure-CPU builds."""
    return False

def llama_print_system_info() -> String:
    """ Return human-readable runtime ISA and memory capabilities string."""
    return "llamojo (Pure Mojo 1.1.0) | " + simd_info() + " | mmap=1 | mlock=1"

# ─── Default Parameters ──────────────────────────────────────────────────────

def llama_model_default_params() -> llama_model_params:
    """ Return default `llama_model_params` with mmap enabled."""
    return llama_model_params(
        n_gpu_layers=0,
        split_mode=llama_split_mode.LLAMA_SPLIT_MODE_NONE,
        main_gpu=0,
        vocab_only=False,
        use_mmap=True,
        use_mlock=False,
        check_tensors=True,
    )

def llama_context_default_params() -> llama_context_params:
    """ Return default `llama_context_params` sized to performance CPU cores."""
    var hw_threads = Int32(max(1, num_performance_cores()))
    return llama_context_params(
        n_ctx=512,
        n_batch=2048,
        n_ubatch=512,
        n_seq_max=1,
        n_threads=hw_threads,
        n_threads_batch=hw_threads,
        rope_scaling_type=llama_rope_scaling_type.LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        rope_freq_base=0.0,
        rope_freq_scale=0.0,
        type_k=GGMLType.F16,
        type_v=GGMLType.F16,
        embeddings=False,
        offload_kqv=True,
        flash_attn=False,
    )

def llama_model_quantize_default_params() -> llama_model_quantize_params:
    """ Return default `llama_model_quantize_params` targeting Q4_K."""
    return llama_model_quantize_params(
        nthread=Int32(max(1, num_performance_cores())),
        ftype=GGMLType.Q4_K,
        output_tensor_type=GGMLType.F16,
        token_embedding_type=GGMLType.F16,
        allow_requantize=False,
        quantize_output_tensor=True,
        only_copy=False,
        pure=False,
        keep_split=False,
    )

# ─── Model Load & Free API ───────────────────────────────────────────────────

def llama_model_load_from_file(
        path_model: String,
        params: llama_model_params,
    ) -> llama_model_p:
    """ Load a GGUF model from `path_model` and return an allocated model handle."""
    try:
        var gguf = gguf_load_from_file(
            path_model,
            use_mmap=params.use_mmap,
            use_mlock=params.use_mlock,
            vocab_only=params.vocab_only,
            check_tensors=params.check_tensors,
        )
        var cfg = gguf.build_model_config()
        var model = llama_model(gguf^, cfg^, params.copy())
        if model.config.arch == "gemma4":
            gemma4_apply_layer_plan(model)
        elif model.config.arch == "gemma3":
            gemma3_apply_layer_plan(model)
        var model_ptr = unsafe_alloc[llama_model](1)
        model_ptr.unsafe_write(model^)
        return model_ptr
    except e:
        print("llama_model_load_from_file error:", e)
        return null_ptr[llama_model]()

def llama_load_model_from_file(
        path_model: String,
        params: llama_model_params,
    ) -> llama_model_p:
    """ Deprecated alias for `llama_model_load_from_file`."""
    return llama_model_load_from_file(path_model, params)

def llama_model_free(model: llama_model_p):
    """ Free GGUF mapping and heap storage associated with `model`."""
    if Int(model) == 0:
        return
    model[].gguf.free()
    model.unsafe_deinit_pointee()
    model.unsafe_free()

def llama_free_model(model: llama_model_p):
    """ Deprecated alias for `llama_model_free`."""
    llama_model_free(model)

# ─── Context Lifecycle API ───────────────────────────────────────────────────

def llama_init_from_model(
        model: llama_model_p,
        params: llama_context_params,
    ) -> llama_context_p:
    """ Initialize an inference execution context for `model`."""
    if Int(model) == 0:
        return null_ptr[llama_context]()
    var ctx_ptr = unsafe_alloc[llama_context](1)
    ctx_ptr.unsafe_write(llama_context(model, params))
    return ctx_ptr

def llama_new_context_with_model(
        model: llama_model_p,
        params: llama_context_params,
    ) -> llama_context_p:
    """ Deprecated alias for `llama_init_from_model`."""
    return llama_init_from_model(model, params)

def llama_free(ctx: llama_context_p):
    """ Free context activations, KV cache, and thread pool."""
    if Int(ctx) == 0:
        return
    ctx[].deinit_storage()
    ctx.unsafe_deinit_pointee()
    ctx.unsafe_free()

# ─── Batch Management API ────────────────────────────────────────────────────

def llama_batch_init(n_tokens: Int32, embd: Int32, n_seq_max: Int32) -> llama_batch:
    """ Allocate a `llama_batch` holding arrays of size `n_tokens`."""
    var n = max(1, Int(n_tokens))
    var token_ptr = unsafe_alloc[llama_token](n)
    var pos_ptr = unsafe_alloc[llama_pos](n)
    var n_seq_id_ptr = unsafe_alloc[Int32](n)
    var seq_id_ptr = unsafe_alloc[Pointer[llama_seq_id, MutUntrackedOrigin]](n)
    var logits_ptr = unsafe_alloc[Int8](n)

    var embd_ptr = null_ptr[Float32]()
    if embd > 0:
        embd_ptr = unsafe_alloc[Float32](n * Int(embd))

    for i in range(n):
        token_ptr[unsafe_offset=i] = 0
        pos_ptr[unsafe_offset=i] = Int32(i)
        n_seq_id_ptr[unsafe_offset=i] = 1
        var seq_arr = unsafe_alloc[llama_seq_id](1)
        seq_arr[unsafe_offset=0] = 0
        seq_id_ptr[unsafe_offset=i] = seq_arr
        logits_ptr[unsafe_offset=i] = 1 if i == n - 1 else 0

    return llama_batch(
        n_tokens=n_tokens,
        token=token_ptr,
        embd=embd_ptr,
        pos=pos_ptr,
        n_seq_id=n_seq_id_ptr,
        seq_id=seq_id_ptr,
        logits=logits_ptr,
    )

def llama_batch_get_one(tokens: Pointer[llama_token, MutUntrackedOrigin], n_tokens: Int32) -> llama_batch:
    """ Create a view `llama_batch` over contiguous tokens with auto-incrementing positions."""
    var batch = llama_batch_init(n_tokens, embd=0, n_seq_max=1)
    for i in range(Int(n_tokens)):
        batch.token[unsafe_offset=i] = tokens[unsafe_offset=i]
        batch.pos[unsafe_offset=i] = Int32(i)
        batch.logits[unsafe_offset=i] = 1 if i == Int(n_tokens) - 1 else 0
    return batch^

def llama_batch_free(mut batch: llama_batch):
    """ Release heap arrays allocated by `llama_batch_init`."""
    if Int(batch.token) != 0:
        batch.token.unsafe_free()
    if Int(batch.pos) != 0:
        batch.pos.unsafe_free()
    if Int(batch.n_seq_id) != 0:
        batch.n_seq_id.unsafe_free()
    if Int(batch.seq_id) != 0:
        for i in range(Int(batch.n_tokens)):
            batch.seq_id[unsafe_offset=i].unsafe_free()
        batch.seq_id.unsafe_free()
    if Int(batch.logits) != 0:
        batch.logits.unsafe_free()
    if Int(batch.embd) != 0:
        batch.embd.unsafe_free()
    var z: Int = 0
    batch.token = Pointer[llama_token, MutUntrackedOrigin](unsafe_from_address=z)
    batch.n_tokens = 0

# ─── Inference: llama_decode Engine ──────────────────────────────────────────

def _load_token_embedding(model: llama_model_p, batch: llama_batch, tok_idx: Int, dst: FloatPtr):
    """ Write the input embedding of batch entry `tok_idx` (from `batch.embd` or the token id)."""
    var dim = model[].config.hidden_dim
    if Int(batch.embd) != 0:
        unsafe_memcpy(dest=dst, src=batch.embd.unsafe_offset(tok_idx * dim), count=dim)
        return
    var emb_type = model[].token_embd_type
    var bpr = (dim // Int(ggml_block_size(emb_type))) * Int(ggml_type_size(emb_type))
    var row_ptr = model[].token_embd.unsafe_offset(Int(batch.token[unsafe_offset=tok_idx]) * bpr)
    dequantize_row(emb_type, row_ptr, dst, dim)
    # Gemma scales token embeddings by sqrt(hidden_dim); embeddings passed in `batch.embd` are used
    # as they are (llama.cpp scales token inputs only).
    var scale = model[].config.embd_scale
    if scale != 1.0:
        for i in range(dim):
            dst[unsafe_offset=i] *= scale

def _emit_dense_outputs(ctx: llama_context_p, batch: llama_batch, start: Int, n: Int, hidden: FloatPtr):
    """ Logits (when requested) and embeddings for batch entries `[start, start + n)`.

    `hidden[n, dim]` holds their final hidden states. Runs of consecutive entries with logits go
    through the LM head together.
    """
    var model = ctx[].model
    var cfg = model[].config
    var dim = cfg.hidden_dim
    var vocab_size = max(1, cfg.vocab_size)
    var n_out = min(n, ctx[].n_batch - start)  # only n_batch rows of logits are allocated
    var t = 0
    while t < n_out:
        if batch.logits[unsafe_offset=start + t] == 0:
            t += 1
            continue
        var end = t + 1
        while end < n_out and batch.logits[unsafe_offset=start + end] != 0:
            end += 1
        var out_logits = ctx[].logits.unsafe_offset((start + t) * vocab_size)
        lm_head_batch(
            model[].output_weight_type, model[].output_weight, vocab_size, dim, model[].output_norm, cfg.norm_eps,
            hidden.unsafe_offset(t * dim), end - t, out_logits, ctx[].pool.workers,
        )
        if cfg.logit_softcap > 0.0:
            apply_logit_softcapping(out_logits, (end - t) * vocab_size, cfg.logit_softcap)
        t = end
    if Int(ctx[].embeddings) != 0:
        unsafe_memcpy(dest=ctx[].embeddings.unsafe_offset(start * dim), src=hidden, count=n * dim)

def _collect_attn_slots(
        ctx: llama_context_p, seq_id: llama_seq_id, pos: Int, dst: Pointer[Int32, MutUntrackedOrigin],
        window: Int = -1,
    ) -> Int:
    """ List the KV slots that a token of `seq_id` at `pos` attends (itself included); returns the count.

    `window` is the sliding window (0: none); -1 takes the model's `sliding_window`.
    """
    var w = window if window >= 0 else ctx[].model[].config.sliding_window
    var min_pos = pos - w + 1 if (w > 0 and pos >= w) else 0
    var n = 0
    for i in range(ctx[].max_ctx):
        if ctx[].kv_cache.has_seq(i, seq_id):
            var cell_pos = Int(ctx[].kv_cache.cells[unsafe_offset=i].pos)
            if cell_pos >= min_pos and cell_pos <= pos:
                dst[unsafe_offset=n] = Int32(i)
                n += 1
    return n

def _decode_multi_seq_batched(ctx: llama_context_p, batch: llama_batch):
    """ Decode tokens of any mix of sequences, up to `DENSE_UBATCH` through each layer together.

    Equivalent to decoding the entries one at a time in batch order. The caller has checked that the
    batch fits in the KV cache and that the model supports `forward_dense_batch`.
    """
    var model = ctx[].model
    var dim = model[].config.hidden_dim
    var max_ctx = ctx[].max_ctx
    var n_tokens = Int(batch.n_tokens)
    var ubatch = min(n_tokens, DENSE_UBATCH)
    var hidden = unsafe_alloc[Float32](ubatch * dim)
    var kv_slots = unsafe_alloc[Int32](ubatch)
    var attn_slots = unsafe_alloc[Int32](ubatch * max_ctx)
    var n_attn_slots = unsafe_alloc[Int32](ubatch)
    # Gemma 3: `attn_slots` is the global-layer list (no window), these the sliding-layer list.
    var g3 = model[].config.arch == "gemma3"
    var swa_window = model[].config.sliding_window
    var attn_slots_swa = unsafe_alloc[Int32](ubatch * max_ctx) if g3 else null_ptr[Int32]()
    var n_attn_slots_swa = unsafe_alloc[Int32](ubatch) if g3 else null_ptr[Int32]()
    var read_by = unsafe_alloc[Int32](max_ctx)  # last ubatch (by start index) that attends each slot
    for i in range(max_ctx):
        read_by[unsafe_offset=i] = -1

    var start = 0
    while start < n_tokens:
        var n = 0
        while n < ubatch and start + n < n_tokens:
            var pos = batch.pos[unsafe_offset=start + n]
            var sid = batch.seq_id[unsafe_offset=start + n][unsafe_offset=0] if Int(batch.seq_id) != 0 else 0
            var slot = ctx[].kv_cache.alloc_slot(pos, sid)
            # An earlier token of this ubatch attends the slot being overwritten (a position decoded
            # twice): run that token first. Allocating again in the next ubatch returns the same slot.
            if read_by[unsafe_offset=slot] == Int32(start):
                break
            kv_slots[unsafe_offset=n] = Int32(slot)
            var mine = attn_slots.unsafe_offset(n * max_ctx)
            var n_mine = _collect_attn_slots(ctx, sid, Int(pos), mine, 0 if g3 else -1)
            n_attn_slots[unsafe_offset=n] = Int32(n_mine)
            if g3:
                n_attn_slots_swa[unsafe_offset=n] = Int32(
                    _collect_attn_slots(ctx, sid, Int(pos), attn_slots_swa.unsafe_offset(n * max_ctx), swa_window)
                )
            for i in range(n_mine):
                read_by[unsafe_offset=Int(mine[unsafe_offset=i])] = Int32(start)
            _load_token_embedding(model, batch, start + n, hidden.unsafe_offset(n * dim))
            n += 1
        forward_dense_batch(
            model[].layers.unsafe_ptr(), model[].config, n, batch.pos.unsafe_offset(start), hidden,
            ctx[].kv_cache.k_f32, ctx[].kv_cache.v_f32, max_ctx, ctx[].pool.sh,
            kv_slots=kv_slots, attn_slots=attn_slots, n_attn_slots=n_attn_slots,
            attn_slots_swa=attn_slots_swa, n_attn_slots_swa=n_attn_slots_swa,
        )
        _emit_dense_outputs(ctx, batch, start, n, hidden)
        unsafe_memcpy(dest=ctx[].x, src=hidden.unsafe_offset((n - 1) * dim), count=dim)
        start += n

    hidden.unsafe_free()
    kv_slots.unsafe_free()
    attn_slots.unsafe_free()
    n_attn_slots.unsafe_free()
    read_by.unsafe_free()
    if g3:
        attn_slots_swa.unsafe_free()
        n_attn_slots_swa.unsafe_free()

def llama_decode(ctx: llama_context_p, batch: llama_batch) -> Int32:
    """ Run full autoregressive transformer forward pass on tokens in `batch`.

    Returns 0 on success, -1 on invalid arguments, and 1 if the batch does not fit in the KV cache
    (as in llama.cpp). On a nonzero return nothing is decoded and the cache is unchanged.
    """
    if Int(ctx) == 0 or batch.n_tokens <= 0:
        return -1

    var model = ctx[].model
    var cfg = model[].config
    var dim = cfg.hidden_dim
    var vocab_size = max(1, cfg.vocab_size)
    var n_tokens = Int(batch.n_tokens)
    var sh = ctx[].pool.sh
    var workers = ctx[].pool.workers

    # Dense models switch to slot-indexed KV once any sequence other than 0 is used. The switch is
    # sticky: position-indexed writes would overwrite slots owned by other sequences.
    var multi_seq = cfg.arch != "gemma4" and ctx[].kv_cache.multi_seq_active
    if cfg.arch != "gemma4" and not multi_seq and Int(batch.seq_id) != 0:
        for t in range(n_tokens):
            if batch.seq_id[unsafe_offset=t][unsafe_offset=0] != 0:
                multi_seq = True
                break

    # Reject batches that do not fit before touching the cache
    if multi_seq:
        var seq_ids = List[llama_seq_id]()
        for t in range(n_tokens):
            seq_ids.append(batch.seq_id[unsafe_offset=t][unsafe_offset=0] if Int(batch.seq_id) != 0 else 0)
        if not ctx[].kv_cache.can_alloc(batch.pos, seq_ids):
            return 1
        ctx[].kv_cache.multi_seq_active = True
    else:
        for t in range(n_tokens):
            var p = Int(batch.pos[unsafe_offset=t])
            if p < 0 or p >= ctx[].max_ctx:
                return 1

    if cfg.arch == "gemma4":
        var has_embd = Int(batch.embd) != 0
        for tok_idx in range(n_tokens):
            var pos = Int(batch.pos[unsafe_offset=tok_idx])

            # Dedicated Gemma 4 forward execution pipeline (supports both token IDs and batch.embd)
            if has_embd:
                forward_gemma4_single_embd(
                    batch.embd.unsafe_offset(tok_idx * dim),
                    pos,
                    cfg,
                    model[].token_embd,
                    model[].token_embd_type,
                    model[].per_layer_token_embd,
                    model[].per_layer_token_embd_type,
                    model[].per_layer_model_proj,
                    model[].per_layer_model_proj_type,
                    model[].per_layer_proj_norm,
                    model[].layers.unsafe_ptr(),
                    ctx[].kv_cache.k_f32,
                    ctx[].kv_cache.v_f32,
                    ctx[].max_ctx,
                    ctx[].x,
                    ctx[].xb,
                    ctx[].xb2,
                    ctx[].hb,
                    ctx[].hb2,
                    ctx[].q,
                    ctx[].k_buf,
                    ctx[].v_buf,
                    ctx[].att_buf,
                    ctx[].ple_buf,
                    ctx[].ple_tok_buf,
                    ctx[].ple_proj_buf,
                    ctx[].gate_buf,
                    ctx[].proj_buf,
                )
            else:
                var token = batch.token[unsafe_offset=tok_idx]
                forward_gemma4_single_token(
                    token,
                    pos,
                    cfg,
                    model[].token_embd,
                    model[].token_embd_type,
                    model[].per_layer_token_embd,
                    model[].per_layer_token_embd_type,
                    model[].per_layer_model_proj,
                    model[].per_layer_model_proj_type,
                    model[].per_layer_proj_norm,
                    model[].layers.unsafe_ptr(),
                    ctx[].kv_cache.k_f32,
                    ctx[].kv_cache.v_f32,
                    ctx[].max_ctx,
                    ctx[].x,
                    ctx[].xb,
                    ctx[].xb2,
                    ctx[].hb,
                    ctx[].hb2,
                    ctx[].q,
                    ctx[].k_buf,
                    ctx[].v_buf,
                    ctx[].att_buf,
                    ctx[].ple_buf,
                    ctx[].ple_tok_buf,
                    ctx[].ple_proj_buf,
                    ctx[].gate_buf,
                    ctx[].proj_buf,
                )

            # Gemma 4 Final Output Norm + Tied LM-Head + Softcapping
            if batch.logits[unsafe_offset=tok_idx] != 0 and tok_idx < ctx[].n_batch:
                var xbp = sh[].xbp
                rms_norm(xbp, ctx[].x, model[].output_norm, dim, cfg.norm_eps)

                var out_logits = ctx[].logits.unsafe_offset(tok_idx * vocab_size)
                gemv_quant(
                    out_logits,
                    model[].output_weight,
                    model[].output_weight_type,
                    xbp,
                    vocab_size,
                    dim,
                    workers,
                )

                # Gemma 4 Logit Softcapping
                if cfg.logit_softcap > 0.0:
                    apply_logit_softcapping(out_logits, vocab_size, cfg.logit_softcap)

            if Int(ctx[].embeddings) != 0:
                var embd_dest = ctx[].embeddings.unsafe_offset(tok_idx * dim)
                unsafe_memcpy(dest=embd_dest, src=ctx[].x, count=dim)

        ctx[].n_tokens += n_tokens
        return 0

    # Dense architectures (Llama, Mistral, Ministral, Gemma 3)
    var layers = model[].layers.unsafe_ptr()
    var g3 = cfg.arch == "gemma3"
    if g3 and not dense_batch_supported(layers, cfg.n_layers):
        return -1  # Gemma 3 runs only in the batched path (the loader checks every tensor)
    if multi_seq and dense_batch_supported(layers, cfg.n_layers):
        # Single tokens too, so that logits do not depend on how the sequences are grouped in batches
        _decode_multi_seq_batched(ctx, batch)
    elif (n_tokens > 1 or g3) and not multi_seq and dense_batch_supported(layers, cfg.n_layers):
        # Batched prefill: up to DENSE_UBATCH tokens go through each layer together
        var ubatch = min(n_tokens, DENSE_UBATCH)
        var hidden = unsafe_alloc[Float32](ubatch * dim)
        var start = 0
        while start < n_tokens:
            var n = min(ubatch, n_tokens - start)
            for t in range(n):
                _load_token_embedding(model, batch, start + t, hidden.unsafe_offset(t * dim))
                var p = batch.pos[unsafe_offset=start + t]
                ctx[].kv_cache.mark_cell(Int(p), p, 0)
            forward_dense_batch(
                layers, cfg, n, batch.pos.unsafe_offset(start), hidden,
                ctx[].kv_cache.k_f32, ctx[].kv_cache.v_f32, ctx[].max_ctx, sh,
            )
            _emit_dense_outputs(ctx, batch, start, n, hidden)
            unsafe_memcpy(dest=ctx[].x, src=hidden.unsafe_offset((n - 1) * dim), count=dim)
            start += n
        hidden.unsafe_free()
    elif multi_seq:
        # MoE and partial models: one token at a time
        var attn_slots = unsafe_alloc[Int32](ctx[].max_ctx)
        for tok_idx in range(n_tokens):
            var pos = Int(batch.pos[unsafe_offset=tok_idx])
            var sid: llama_seq_id = 0
            if Int(batch.seq_id) != 0:
                sid = batch.seq_id[unsafe_offset=tok_idx][unsafe_offset=0]
            var kv_slot = ctx[].kv_cache.alloc_slot(Int32(pos), sid)
            var n_attn_slots = _collect_attn_slots(ctx, sid, pos, attn_slots)

            _load_token_embedding(model, batch, tok_idx, ctx[].x)

            def worker_fn_ms(wid: Int) {imm}:
                for l in range(cfg.n_layers):
                    var lw = model[].layers[l].copy()
                    forward_layer_dense(
                        l,
                        pos,
                        lw,
                        cfg,
                        ctx[].x,
                        ctx[].xb,
                        ctx[].xb2,
                        ctx[].hb,
                        ctx[].hb2,
                        ctx[].q,
                        ctx[].k_buf,
                        ctx[].v_buf,
                        ctx[].att_buf,
                        ctx[].kv_cache.k_f32,
                        ctx[].kv_cache.v_f32,
                        ctx[].max_ctx,
                        wid,
                        sh,
                        kv_slot=kv_slot,
                        attn_slots=attn_slots,
                        n_attn_slots=n_attn_slots,
                    )

            if workers == 1:
                worker_fn_ms(0)
            else:
                parallelize(worker_fn_ms, workers, workers)
            _emit_dense_outputs(ctx, batch, tok_idx, 1, ctx[].x)
        attn_slots.unsafe_free()
    else:
        # One token at a time (generation, MoE and partial models)
        for tok_idx in range(n_tokens):
            var pos = Int(batch.pos[unsafe_offset=tok_idx])
            ctx[].kv_cache.mark_cell(pos, Int32(pos), 0)
            _load_token_embedding(model, batch, tok_idx, ctx[].x)

            def worker_fn(wid: Int) {imm}:
                for l in range(cfg.n_layers):
                    var lw = model[].layers[l].copy()
                    forward_layer_dense(
                        l,
                        pos,
                        lw,
                        cfg,
                        ctx[].x,
                        ctx[].xb,
                        ctx[].xb2,
                        ctx[].hb,
                        ctx[].hb2,
                        ctx[].q,
                        ctx[].k_buf,
                        ctx[].v_buf,
                        ctx[].att_buf,
                        ctx[].kv_cache.k_f32,
                        ctx[].kv_cache.v_f32,
                        ctx[].max_ctx,
                        wid,
                        sh,
                    )

            if workers == 1:
                worker_fn(0)
            else:
                parallelize(worker_fn, workers, workers)
            # Outputs must be taken now: ctx.x is overwritten by the next token
            _emit_dense_outputs(ctx, batch, tok_idx, 1, ctx[].x)

    ctx[].n_tokens += n_tokens
    return 0

def llama_encode(ctx: llama_context_p, batch: llama_batch) -> Int32:
    """ Alias for encoder-only or prompt prefill forward pass."""
    return llama_decode(ctx, batch)

# ─── Logits & Embeddings Extraction ──────────────────────────────────────────

@always_inline
def llama_get_logits(ctx: llama_context_p) -> FloatPtr:
    """ Return pointer to output logits for the last token decoded."""
    if Int(ctx) == 0:
        return null_ptr[Float32]()
    return ctx[].logits

@always_inline
def llama_get_logits_ith(ctx: llama_context_p, i: Int32) -> FloatPtr:
    """ Return pointer to output logits for the $i$-th token in the last batch."""
    if Int(ctx) == 0:
        return null_ptr[Float32]()
    var vocab_size = max(1, ctx[].vocab_size)
    return ctx[].logits.unsafe_offset(Int(i) * vocab_size)

@always_inline
def llama_get_embeddings(ctx: llama_context_p) -> FloatPtr:
    """ Return pointer to normalized embeddings."""
    if Int(ctx) == 0:
        return null_ptr[Float32]()
    return ctx[].embeddings


def llama_model_from_memory(
        var config: ModelConfig,
        token_embd: FloatPtr,
        output_norm: FloatPtr,
        output_weight: FloatPtr,
        var layers: List[LayerWeights],
    ) -> llama_model_p:
    """ Allocate a non-owning `llama_model` bound directly to in-memory FP32 weight buffers."""
    var params = llama_model_default_params()
    params.use_mmap = False
    var model = llama_model(
        config^,
        token_embd,
        output_norm,
        output_weight,
        layers^,
        params,
    )
    var model_ptr = unsafe_alloc[llama_model](1)
    model_ptr.unsafe_write(model^)
    return model_ptr


def llama_model_rebind_weights(
        model: llama_model_p,
        token_embd: FloatPtr,
        output_norm: FloatPtr,
        output_weight: FloatPtr,
        layers: List[LayerWeights],
    ):
    """ Rebind an existing `llama_model` to updated in-memory FP32 weight buffers with zero allocations."""
    if Int(model) == 0:
        return
    model[].token_embd = token_embd.unsafe_bitcast[UInt8]()
    model[].token_embd_type = GGMLType.F32
    model[].output_norm = output_norm
    if Int(output_weight) != 0:
        model[].output_weight = output_weight.unsafe_bitcast[UInt8]()
    else:
        model[].output_weight = model[].token_embd
    model[].output_weight_type = GGMLType.F32
    var n_copy = min(len(model[].layers), len(layers))
    for l in range(n_copy):
        model[].layers[l] = layers[l].copy()


def llama_compute_token_logprob(
        logits: FloatPtr,
        vocab_size: Int,
        target_token: llama_token,
    ) -> Float32:
    """ Compute `log_softmax(logits)[target_token]` in a single numerically stable pass."""
    var tid = Int(target_token)
    if Int(logits) == 0 or vocab_size <= 0 or tid < 0 or tid >= vocab_size:
        return Float32(-1e30)
    var max_val = logits[unsafe_offset=0]
    for i in range(1, vocab_size):
        var v = logits[unsafe_offset=i]
        if v > max_val:
            max_val = v
    var sum_exp: Float32 = 0.0
    for i in range(vocab_size):
        sum_exp += exp(logits[unsafe_offset=i] - max_val)
    var log_z = max_val + log(sum_exp)
    return logits[unsafe_offset=tid] - log_z

# ─── KV Cache API ────────────────────────────────────────────────────────────

def llama_kv_cache_clear(ctx: llama_context_p):
    """ Clear all entries in the context KV cache."""
    if Int(ctx) != 0:
        ctx[].kv_cache.clear()

def llama_kv_cache_seq_rm(ctx: llama_context_p, seq_id: llama_seq_id, p0: llama_pos, p1: llama_pos) -> Bool:
    """ Remove KV cache slots for `seq_id` within `[p0, p1)`."""
    if Int(ctx) == 0:
        return False
    return ctx[].kv_cache.seq_rm(seq_id, p0, p1)

def llama_kv_cache_seq_cp(ctx: llama_context_p, seq_id_src: llama_seq_id, seq_id_dst: llama_seq_id, p0: llama_pos, p1: llama_pos):
    """ Copy KV cache slots from `seq_id_src` to `seq_id_dst` over `[p0, p1)`."""
    if Int(ctx) != 0:
        ctx[].kv_cache.seq_cp(seq_id_src, seq_id_dst, p0, p1)

def llama_kv_cache_seq_keep(ctx: llama_context_p, seq_id: llama_seq_id):
    """ Evict all KV cache slots except those belonging to `seq_id`."""
    if Int(ctx) != 0:
        ctx[].kv_cache.seq_keep(seq_id)

def llama_kv_cache_seq_add(ctx: llama_context_p, seq_id: llama_seq_id, p0: llama_pos, p1: llama_pos, delta: llama_pos):
    """ Shift cached token positions for `seq_id` in `[p0, p1)` by `delta`."""
    if Int(ctx) != 0:
        ctx[].kv_cache.seq_add(seq_id, p0, p1, delta)

def llama_kv_cache_prefix_restore(ctx: llama_context_p, prompt_len: llama_pos):
    """ Free KV cache slots at `pos >= prompt_len`, preserving the shared prompt prefix."""
    if Int(ctx) != 0:
        ctx[].kv_cache.prefix_restore(prompt_len)

# ─── Context State Serialization API (Gap 4: save_state & load_state) ────────

# "LLAMOJO2": version 1 ("LLAMOJOS") stored truncated cell metadata and no multi-sequence flag
comptime STATE_MAGIC: UInt64 = 0x4C4C414D4F4A4F32
# magic, n_tokens, max_ctx, total size, multi_seq_active (8 bytes each)
comptime STATE_HEADER_BYTES: Int = 40

@always_inline
def llama_state_get_size(ctx: llama_context_p) -> UInt64:
    """ Return exact byte size needed to serialize context state (KV cache + metadata)."""
    if Int(ctx) == 0:
        return 0
    var total_layer_tokens = ctx[].kv_cache.n_layer_kv * ctx[].kv_cache.max_ctx
    var kv_floats = total_layer_tokens * ctx[].kv_cache.kv_dim
    var k_f32_bytes = kv_floats * 4
    var v_f32_bytes = kv_floats * 4

    var k_q8_bytes = 0
    var v_q8_bytes = 0
    if ctx[].kv_cache.type_k == GGMLType.Q8_0 or ctx[].kv_cache.type_v == GGMLType.Q8_0:
        var bpt = (ctx[].kv_cache.kv_dim // 32) * 34
        k_q8_bytes = total_layer_tokens * bpt
        v_q8_bytes = total_layer_tokens * bpt

    var cells_bytes = ctx[].kv_cache.max_ctx * size_of[LlamaKVCell]()
    return UInt64(STATE_HEADER_BYTES + cells_bytes + k_f32_bytes + v_f32_bytes + k_q8_bytes + v_q8_bytes)

def llama_state_get_data(ctx: llama_context_p, dst: BytePtr, size: UInt64) -> UInt64:
    """ Serialize context state into dst buffer. Returns number of bytes written."""
    if Int(ctx) == 0 or Int(dst) == 0:
        return 0
    var needed = llama_state_get_size(ctx)
    if size < needed:
        return 0

    var total_layer_tokens = ctx[].kv_cache.n_layer_kv * ctx[].kv_cache.max_ctx
    var kv_floats = total_layer_tokens * ctx[].kv_cache.kv_dim
    var k_f32_bytes = kv_floats * 4
    var v_f32_bytes = kv_floats * 4

    var k_q8_bytes = 0
    var v_q8_bytes = 0
    if ctx[].kv_cache.type_k == GGMLType.Q8_0 or ctx[].kv_cache.type_v == GGMLType.Q8_0:
        var bpt = (ctx[].kv_cache.kv_dim // 32) * 34
        k_q8_bytes = total_layer_tokens * bpt
        v_q8_bytes = total_layer_tokens * bpt

    var cells_bytes = ctx[].kv_cache.max_ctx * size_of[LlamaKVCell]()

    # 1. Header
    var u64_ptr = dst.unsafe_bitcast[UInt64]()
    u64_ptr[unsafe_offset=0] = STATE_MAGIC
    u64_ptr[unsafe_offset=1] = UInt64(ctx[].n_tokens)
    u64_ptr[unsafe_offset=2] = UInt64(ctx[].kv_cache.max_ctx)
    u64_ptr[unsafe_offset=3] = needed
    u64_ptr[unsafe_offset=4] = UInt64(1) if ctx[].kv_cache.multi_seq_active else UInt64(0)

    var off: Int = STATE_HEADER_BYTES

    # 2. Cells metadata
    unsafe_memcpy(dest=dst.unsafe_offset(off), src=ctx[].kv_cache.cells.unsafe_bitcast[UInt8](), count=cells_bytes)
    off += cells_bytes

    # 3. K f32 buffer
    unsafe_memcpy(dest=dst.unsafe_offset(off), src=ctx[].kv_cache.k_f32.unsafe_bitcast[UInt8](), count=k_f32_bytes)
    off += k_f32_bytes

    # 4. V f32 buffer
    unsafe_memcpy(dest=dst.unsafe_offset(off), src=ctx[].kv_cache.v_f32.unsafe_bitcast[UInt8](), count=v_f32_bytes)
    off += v_f32_bytes

    # 5. Q8 buffers if active
    if k_q8_bytes > 0 and Int(ctx[].kv_cache.k_q8) != 0:
        unsafe_memcpy(dest=dst.unsafe_offset(off), src=ctx[].kv_cache.k_q8, count=k_q8_bytes)
        off += k_q8_bytes
    if v_q8_bytes > 0 and Int(ctx[].kv_cache.v_q8) != 0:
        unsafe_memcpy(dest=dst.unsafe_offset(off), src=ctx[].kv_cache.v_q8, count=v_q8_bytes)
        off += v_q8_bytes

    return UInt64(off)

def llama_state_set_data(ctx: llama_context_p, src: BytePtr, size: UInt64) -> UInt64:
    """ Restore context state from src buffer. Returns number of bytes read.

    Returns 0 and leaves the context unchanged if the state has another format version or was saved
    from a context with a different shape.
    """
    if Int(ctx) == 0 or Int(src) == 0:
        return 0
    if size < UInt64(STATE_HEADER_BYTES):
        return 0

    var u64_ptr = src.unsafe_bitcast[UInt64]()
    var magic = u64_ptr[unsafe_offset=0]
    if magic != STATE_MAGIC:
        return 0

    var saved_n_tokens = Int(u64_ptr[unsafe_offset=1])
    var saved_max_ctx = Int(u64_ptr[unsafe_offset=2])
    var expected_size = u64_ptr[unsafe_offset=3]

    if saved_max_ctx != ctx[].kv_cache.max_ctx or size < expected_size:
        return 0
    if expected_size != llama_state_get_size(ctx):
        return 0

    var total_layer_tokens = ctx[].kv_cache.n_layer_kv * ctx[].kv_cache.max_ctx
    var kv_floats = total_layer_tokens * ctx[].kv_cache.kv_dim
    var k_f32_bytes = kv_floats * 4
    var v_f32_bytes = kv_floats * 4

    var k_q8_bytes = 0
    var v_q8_bytes = 0
    if ctx[].kv_cache.type_k == GGMLType.Q8_0 or ctx[].kv_cache.type_v == GGMLType.Q8_0:
        var bpt = (ctx[].kv_cache.kv_dim // 32) * 34
        k_q8_bytes = total_layer_tokens * bpt
        v_q8_bytes = total_layer_tokens * bpt

    var cells_bytes = ctx[].kv_cache.max_ctx * size_of[LlamaKVCell]()

    ctx[].n_tokens = saved_n_tokens
    ctx[].kv_cache.multi_seq_active = u64_ptr[unsafe_offset=4] != 0

    var off: Int = STATE_HEADER_BYTES

    # 2. Cells metadata
    unsafe_memcpy(dest=ctx[].kv_cache.cells.unsafe_bitcast[UInt8](), src=src.unsafe_offset(off), count=cells_bytes)
    off += cells_bytes

    # 3. K f32 buffer
    unsafe_memcpy(dest=ctx[].kv_cache.k_f32.unsafe_bitcast[UInt8](), src=src.unsafe_offset(off), count=k_f32_bytes)
    off += k_f32_bytes

    # 4. V f32 buffer
    unsafe_memcpy(dest=ctx[].kv_cache.v_f32.unsafe_bitcast[UInt8](), src=src.unsafe_offset(off), count=v_f32_bytes)
    off += v_f32_bytes

    # 5. Q8 buffers if active
    if k_q8_bytes > 0 and Int(ctx[].kv_cache.k_q8) != 0:
        unsafe_memcpy(dest=ctx[].kv_cache.k_q8, src=src.unsafe_offset(off), count=k_q8_bytes)
        off += k_q8_bytes
    if v_q8_bytes > 0 and Int(ctx[].kv_cache.v_q8) != 0:
        unsafe_memcpy(dest=ctx[].kv_cache.v_q8, src=src.unsafe_offset(off), count=v_q8_bytes)
        off += v_q8_bytes

    return UInt64(off)

# ─── Model Metadata & Architecture Reflection ────────────────────────────────

@always_inline
def llama_model_n_params(model: llama_model_p) -> UInt64:
    """ Return total parameter count of `model`."""
    if Int(model) == 0:
        return 0
    return model[].n_params

@always_inline
def llama_model_size(model: llama_model_p) -> UInt64:
    """ Return total tensor storage size in bytes for `model`."""
    if Int(model) == 0:
        return 0
    return model[].total_bytes

@always_inline
def llama_model_n_embd(model: llama_model_p) -> Int32:
    """ Return hidden embedding dimension of `model`."""
    if Int(model) == 0:
        return 0
    return Int32(model[].config.hidden_dim)

@always_inline
def llama_model_n_layer(model: llama_model_p) -> Int32:
    """ Return number of transformer layers in `model`."""
    if Int(model) == 0:
        return 0
    return Int32(model[].config.n_layers)

@always_inline
def llama_model_n_head(model: llama_model_p) -> Int32:
    """ Return number of attention query heads in `model`."""
    if Int(model) == 0:
        return 0
    return Int32(model[].config.n_heads)

@always_inline
def llama_model_n_head_kv(model: llama_model_p) -> Int32:
    """ Return number of key/value attention heads in `model`."""
    if Int(model) == 0:
        return 0
    return Int32(model[].config.n_kv_heads)

@always_inline
def llama_model_n_ctx_train(model: llama_model_p) -> Int32:
    """ Return maximum training context length of `model`."""
    if Int(model) == 0:
        return 0
    return Int32(model[].config.max_seq_len)

@always_inline
def llama_model_n_vocab(model: llama_model_p) -> Int32:
    """ Return vocabulary size of `model`."""
    if Int(model) == 0:
        return 0
    return Int32(model[].config.vocab_size)

@always_inline
def llama_model_rope_freq_scale_train(model: llama_model_p) -> Float32:
    """ Return training RoPE frequency scaling factor of `model`."""
    if Int(model) == 0:
        return 1.0
    return model[].config.rope_freq_scale

def llama_model_desc(model: llama_model_p) -> String:
    """ Return a formatted summary string describing `model` architecture and quantization."""
    if Int(model) == 0:
        return "null"
    var cfg = model[].config.copy()
    return (
        cfg.arch
        + " ("
        + cfg.name
        + ") "
        + String(cfg.n_layers)
        + "L x "
        + String(cfg.hidden_dim)
        + "D ["
        + ggml_type_name(cfg.quant_type)
        + "]"
    )

def llama_model_meta_val_str(model: llama_model_p, key: String) -> String:
    """ Return string representation of GGUF metadata value for `key`."""
    if Int(model) == 0:
        return ""
    var opt = model[].gguf.metadata.find(key)
    if not opt:
        return ""
    var val = opt.value().copy()
    if val.vtype == 8:
        return val.str_val
    elif val.vtype == 6 or val.vtype == 12:
        return String(val.float_val)
    elif val.vtype == 7:
        return "true" if val.bool_val else "false"
    else:
        return String(val.int_val)

@always_inline
def llama_model_meta_count(model: llama_model_p) -> Int32:
    """ Return number of metadata key-value entries in `model`."""
    if Int(model) == 0:
        return 0
    return Int32(len(model[].gguf.metadata))

@always_inline
def llama_model_has_encoder(model: llama_model_p) -> Bool:
    """ Return True if `model` uses an encoder architecture."""
    if Int(model) == 0:
        return False
    return model[].config.arch == "t5"

@always_inline
def llama_model_has_decoder(model: llama_model_p) -> Bool:
    """ Return True if `model` includes an autoregressive decoder."""
    if Int(model) == 0:
        return False
    return True

@always_inline
def llama_model_is_recurrent(model: llama_model_p) -> Bool:
    """ Return True if `model` uses a recurrent state-space architecture."""
    if Int(model) == 0:
        return False
    var arch = model[].config.arch
    return arch == "mamba" or arch == "rwkv" or "ssm" in arch

# ─── LoRA Adapter Ingestion and Online Merging (Phase 8) ─────────────────────

def llama_adapter_lora_apply(
        model: llama_model_p,
        adapter_path: String,
        scale: Float32 = 1.0,
    ) -> Int32:
    """ Load a LoRA adapter GGUF and apply dynamic additive weights to model."""
    if Int(model) == 0:
        return -1
    try:
        var adapter = llama_lora_adapter(adapter_path)
        var alpha = adapter.alpha
        var rank = adapter.rank
        var eff_scale = scale * adapter.scale
        var multiplier = (alpha / Float32(rank)) * eff_scale

        for i in range(len(adapter.pairs)):
            var pair = adapter.pairs[i]
            var tensor_name = pair.name

            # Check if this tensor matches output or token_embd
            if tensor_name == "token_embd.weight":
                if model[].token_embd_type == GGMLType.F32:
                    var f32_ptr = model[].token_embd.unsafe_bitcast[Float32]()
                    var elems = pair.b_rows * pair.a_cols
                    var delta = unsafe_alloc[Float32](elems)
                    compute_lora_delta(pair, delta, multiplier)
                    for j in range(elems):
                        f32_ptr[unsafe_offset=j] += delta[unsafe_offset=j]
                    delta.unsafe_free()
            elif tensor_name == "output.weight":
                if model[].output_weight_type == GGMLType.F32:
                    var f32_ptr = model[].output_weight.unsafe_bitcast[Float32]()
                    var elems = pair.b_rows * pair.a_cols
                    var delta = unsafe_alloc[Float32](elems)
                    compute_lora_delta(pair, delta, multiplier)
                    for j in range(elems):
                        f32_ptr[unsafe_offset=j] += delta[unsafe_offset=j]
                    delta.unsafe_free()

            # Check layer weights: blk.{l}.{sub_tensor}
            for l in range(len(model[].layers)):
                var pfx = "blk." + String(l) + "."
                if tensor_name.startswith(pfx):
                    var pfx_len = pfx.byte_length()
                    var t_len = tensor_name.byte_length()
                    var sub_span = tensor_name[byte=pfx_len : t_len]
                    var sub = String(sub_span)
                    var target_ptr: BytePtr = null_ptr[UInt8]()
                    var dtype = model[].layers[l].dtype

                    if sub == "attn_q.weight":
                        target_ptr = model[].layers[l].wq
                    elif sub == "attn_k.weight":
                        target_ptr = model[].layers[l].wk
                    elif sub == "attn_v.weight":
                        target_ptr = model[].layers[l].wv
                    elif sub == "attn_output.weight":
                        target_ptr = model[].layers[l].wo
                    elif sub == "ffn_gate.weight":
                        target_ptr = model[].layers[l].w_gate
                    elif sub == "ffn_up.weight":
                        target_ptr = model[].layers[l].w_up
                    elif sub == "ffn_down.weight":
                        target_ptr = model[].layers[l].w_down

                    if Int(target_ptr) != 0 and dtype == GGMLType.F32:
                        var f32_ptr = target_ptr.unsafe_bitcast[Float32]()
                        var elems = pair.b_rows * pair.a_cols
                        var delta = unsafe_alloc[Float32](elems)
                        compute_lora_delta(pair, delta, multiplier)
                        for j in range(elems):
                            f32_ptr[unsafe_offset=j] += delta[unsafe_offset=j]
                        delta.unsafe_free()

        adapter.free()
        return 0
    except:
        return -1

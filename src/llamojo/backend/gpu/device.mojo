""" Portable GPU DeviceContext, Scratchpad Arena, and Weight Staging for llamojo.\n
Targets Mojo 1.2+ (`std.gpu.host.DeviceContext`, `DeviceBuffer`) with zero hardcoded
GPU architectures so the same code compiles and runs across Ada (`sm_89`),
RTX Blackwell (`sm_120`), and Ampere (`sm_80`/`sm_86`).
"""

from std.collections import List
from max.gpu.host import DeviceContext, DeviceBuffer
from std.memory import Pointer
from std.sys import has_accelerator

from ...types import GGMLType, ggml_type_size_in_bytes


def gpu_is_available() -> Bool:
    """ Return True when a Mojo-supported GPU accelerator is available at compile/runtime."""
    return has_accelerator()


def resolve_n_gpu_layers(requested: Int32, n_layers: Int) -> Int:
    """ Resolve the number of transformer layers to offload to GPU (`-1` means all layers)."""
    if not gpu_is_available() or requested == 0 or n_layers <= 0:
        return 0
    if requested < 0:
        return n_layers
    return min(Int(requested), n_layers)


struct GPUScratchpad(Movable):
    """ Runtime-sized device activation scratchpad arena for batched prefill and decode."""
    var max_tokens: Int
    var dim: Int
    var q_dim: Int
    var kv_dim: Int
    var ff_dim: Int
    var vocab_size: Int
    var allocated: Bool

    var hidden: List[DeviceBuffer[DType.float32]]
    var normed: List[DeviceBuffer[DType.float32]]
    var q: List[DeviceBuffer[DType.float32]]
    var k: List[DeviceBuffer[DType.float32]]
    var v: List[DeviceBuffer[DType.float32]]
    var att_out: List[DeviceBuffer[DType.float32]]
    var gate: List[DeviceBuffer[DType.float32]]
    var up: List[DeviceBuffer[DType.float32]]
    var logits: List[DeviceBuffer[DType.float32]]

    def __init__(out self):
        """ Initialize an empty unallocated `GPUScratchpad`."""
        self.max_tokens = 0
        self.dim = 0
        self.q_dim = 0
        self.kv_dim = 0
        self.ff_dim = 0
        self.vocab_size = 0
        self.allocated = False
        self.hidden = List[DeviceBuffer[DType.float32]]()
        self.normed = List[DeviceBuffer[DType.float32]]()
        self.q = List[DeviceBuffer[DType.float32]]()
        self.k = List[DeviceBuffer[DType.float32]]()
        self.v = List[DeviceBuffer[DType.float32]]()
        self.att_out = List[DeviceBuffer[DType.float32]]()
        self.gate = List[DeviceBuffer[DType.float32]]()
        self.up = List[DeviceBuffer[DType.float32]]()
        self.logits = List[DeviceBuffer[DType.float32]]()

    def allocate( mut self,
            ctx: DeviceContext,
            max_tokens: Int,
            dim: Int,
            q_dim: Int,
            kv_dim: Int,
            ff_dim: Int,
            vocab_size: Int,
        ) raises:
        """ Allocate contiguous `DeviceBuffer` scratchpads sized to runtime hyperparameters."""
        self.max_tokens = max(1, max_tokens)
        self.dim = max(1, dim)
        self.q_dim = max(1, q_dim)
        self.kv_dim = max(1, kv_dim)
        self.ff_dim = max(1, ff_dim)
        self.vocab_size = max(1, vocab_size)

        self.hidden.clear()
        self.normed.clear()
        self.q.clear()
        self.k.clear()
        self.v.clear()
        self.att_out.clear()
        self.gate.clear()
        self.up.clear()
        self.logits.clear()

        self.hidden.append(ctx.enqueue_create_buffer[DType.float32](self.max_tokens * self.dim))
        self.normed.append(ctx.enqueue_create_buffer[DType.float32](self.max_tokens * self.dim))
        self.q.append(ctx.enqueue_create_buffer[DType.float32](self.max_tokens * self.q_dim))
        self.k.append(ctx.enqueue_create_buffer[DType.float32](self.max_tokens * self.kv_dim))
        self.v.append(ctx.enqueue_create_buffer[DType.float32](self.max_tokens * self.kv_dim))
        self.att_out.append(ctx.enqueue_create_buffer[DType.float32](self.max_tokens * self.q_dim))
        self.gate.append(ctx.enqueue_create_buffer[DType.float32](self.max_tokens * self.ff_dim))
        self.up.append(ctx.enqueue_create_buffer[DType.float32](self.max_tokens * self.ff_dim))
        self.logits.append(ctx.enqueue_create_buffer[DType.float32](self.max_tokens * self.vocab_size))
        self.allocated = True


struct GPULayerWeights(Movable):
    """ Device-resident weight buffers for one transformer layer (`F32`, `BF16`, or `Q8_0`)."""
    var dtype_q: UInt32
    var dtype_k: UInt32
    var dtype_v: UInt32
    var dtype_o: UInt32
    var dtype_gate: UInt32
    var dtype_up: UInt32
    var dtype_down: UInt32
    var layer_output_scale: Float32

    var attn_norm: List[DeviceBuffer[DType.float32]]
    var ffn_norm: List[DeviceBuffer[DType.float32]]
    var wq: List[DeviceBuffer[DType.uint8]]
    var wk: List[DeviceBuffer[DType.uint8]]
    var wv: List[DeviceBuffer[DType.uint8]]
    var wo: List[DeviceBuffer[DType.uint8]]
    var w_gate: List[DeviceBuffer[DType.uint8]]
    var w_up: List[DeviceBuffer[DType.uint8]]
    var w_down: List[DeviceBuffer[DType.uint8]]

    def __init__(out self):
        """ Initialize empty device weight descriptors for a single layer."""
        self.dtype_q = GGMLType.F32
        self.dtype_k = GGMLType.F32
        self.dtype_v = GGMLType.F32
        self.dtype_o = GGMLType.F32
        self.dtype_gate = GGMLType.F32
        self.dtype_up = GGMLType.F32
        self.dtype_down = GGMLType.F32
        self.layer_output_scale = 1.0
        self.attn_norm = List[DeviceBuffer[DType.float32]]()
        self.ffn_norm = List[DeviceBuffer[DType.float32]]()
        self.wq = List[DeviceBuffer[DType.uint8]]()
        self.wk = List[DeviceBuffer[DType.uint8]]()
        self.wv = List[DeviceBuffer[DType.uint8]]()
        self.wo = List[DeviceBuffer[DType.uint8]]()
        self.w_gate = List[DeviceBuffer[DType.uint8]]()
        self.w_up = List[DeviceBuffer[DType.uint8]]()
        self.w_down = List[DeviceBuffer[DType.uint8]]()


def _upload_bytes(
        ctx: DeviceContext,
        src_ptr: Pointer[UInt8, MutUntrackedOrigin],
        dtype: UInt32,
        n_elements: UInt64,
        mut dst_list: List[DeviceBuffer[DType.uint8]],
    ) raises:
    """ Upload `n_elements` of raw weight bytes (`F32`, `BF16`, or `Q8_0`) to device."""
    if Int(src_ptr) == 0 or n_elements == 0:
        return
    var n_bytes = Int(ggml_type_size_in_bytes(dtype, n_elements))
    if n_bytes <= 0:
        return
    var dev_buf = ctx.enqueue_create_buffer[DType.uint8](n_bytes)
    ctx.enqueue_copy(dev_buf, src_ptr)
    dst_list.append(dev_buf^)


def _upload_f32(
        ctx: DeviceContext,
        src_ptr: Pointer[Float32, MutUntrackedOrigin],
        n_elements: Int,
        mut dst_list: List[DeviceBuffer[DType.float32]],
    ) raises:
    """ Upload `n_elements` Float32 scalars (norms, scales) to device."""
    if Int(src_ptr) == 0 or n_elements <= 0:
        return
    var dev_buf = ctx.enqueue_create_buffer[DType.float32](n_elements)
    ctx.enqueue_copy(dev_buf, src_ptr)
    dst_list.append(dev_buf^)


struct GPUModelWeights(Movable):
    """ Device-staged embeddings, norms, output head, and `n_gpu_layers` transformer layers."""
    var n_gpu_layers: Int
    var token_embd_type: UInt32
    var output_weight_type: UInt32
    var token_embd: List[DeviceBuffer[DType.uint8]]
    var output_norm: List[DeviceBuffer[DType.float32]]
    var output_weight: List[DeviceBuffer[DType.uint8]]
    var per_layer_token_embd: List[DeviceBuffer[DType.uint8]]
    var per_layer_model_proj: List[DeviceBuffer[DType.uint8]]
    var per_layer_proj_norm: List[DeviceBuffer[DType.float32]]
    var layers: List[GPULayerWeights]

    def __init__(out self):
        """ Initialize empty `GPUModelWeights`."""
        self.n_gpu_layers = 0
        self.token_embd_type = GGMLType.F32
        self.output_weight_type = GGMLType.F32
        self.token_embd = List[DeviceBuffer[DType.uint8]]()
        self.output_norm = List[DeviceBuffer[DType.float32]]()
        self.output_weight = List[DeviceBuffer[DType.uint8]]()
        self.per_layer_token_embd = List[DeviceBuffer[DType.uint8]]()
        self.per_layer_model_proj = List[DeviceBuffer[DType.uint8]]()
        self.per_layer_proj_norm = List[DeviceBuffer[DType.float32]]()
        self.layers = List[GPULayerWeights]()

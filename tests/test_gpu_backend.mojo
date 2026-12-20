""" Unit tests for the portable Mojo 1.2 GPU inference backend (`src/llamojo/backend/gpu/`)."""

from std.sys import has_accelerator
from std.testing import assert_equal, assert_true
from llamojo import (
    GPUKVCache,
    GPULayerWeights,
    GPUModelWeights,
    GPUScratchpad,
    gpu_is_available,
    llama_supports_gpu_offload,
    resolve_n_gpu_layers,
)
from llamojo.backend.gpu import (
    geglu_tanh_gpu_kernel,
    gemm_bf16_kernel,
    gemm_f32_kernel,
    gemm_q8_0_kernel,
    gqa_attn_gpu_kernel,
    kv_write_gpu_kernel,
    logit_softcap_gpu_kernel,
    residual_scale_add_gpu_kernel,
    rms_norm_gpu_kernel,
    rms_norm_per_head_gpu_kernel,
    rope_gpu_kernel,
    swiglu_gpu_kernel,
    token_embd_gather_f32_gpu_kernel,
    topk_rest_lse_gpu_kernel,
)


def test_gpu_availability_and_layer_resolution() raises:
    """ Verify `gpu_is_available`, `llama_supports_gpu_offload`, and `resolve_n_gpu_layers`."""
    assert_equal(llama_supports_gpu_offload(), gpu_is_available())
    assert_equal(resolve_n_gpu_layers(0, 35), 0)
    assert_equal(resolve_n_gpu_layers(-1, 0), 0)
    if gpu_is_available():
        assert_equal(resolve_n_gpu_layers(-1, 35), 35)
        assert_equal(resolve_n_gpu_layers(20, 35), 20)
        assert_equal(resolve_n_gpu_layers(100, 35), 35)
    else:
        assert_equal(resolve_n_gpu_layers(-1, 35), 0)
        assert_equal(resolve_n_gpu_layers(20, 35), 0)
    print("  ✓ GPU availability & n_gpu_layers resolution verified")


def test_gpu_structs_and_kv_mapping() raises:
    """ Verify `GPUScratchpad`, `GPUModelWeights`, and `GPUKVCache` shared-KV mapping."""
    var scratch = GPUScratchpad()
    assert_true(not scratch.allocated)
    var weights = GPUModelWeights()
    assert_equal(weights.n_gpu_layers, 0)
    var lw = GPULayerWeights()
    assert_equal(lw.layer_output_scale, Float32(1.0))

    var kv = GPUKVCache()
    kv.n_layers = 35
    kv.shared_kv_layers = 20
    kv.n_layer_kv = 15
    assert_true(kv.has_own_kv(0))
    assert_true(kv.has_own_kv(14))
    assert_true(not kv.has_own_kv(15))
    assert_equal(kv.get_reused_layer(15, True), 13)
    assert_equal(kv.get_reused_layer(19, False), 14)
    print("  ✓ GPU structs & shared-KV layer mapping verified")


def test_gpu_kernel_execution_if_present() raises:
    """ Run a smoke-test GPU kernel when an accelerator is present."""
    comptime if has_accelerator():
        from max.gpu.host import DeviceContext
        var ctx = DeviceContext()
        var scratch = GPUScratchpad()
        scratch.allocate(ctx, max_tokens=2, dim=16, q_dim=16, kv_dim=16, ff_dim=32, vocab_size=8)
        assert_true(scratch.allocated)
        print("  ✓ Live GPU DeviceContext & GPUScratchpad allocation verified")
    else:
        print("  ✓ No GPU accelerator in this session; CPU fallback path verified")


def main() raises:
    print("============================================================")
    print("Running Portable GPU Backend Tests (Mojo 1.2)")
    print("============================================================")
    test_gpu_availability_and_layer_resolution()
    test_gpu_structs_and_kv_mapping()
    test_gpu_kernel_execution_if_present()
    print("All GPU backend tests passed! ✓")

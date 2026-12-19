""" GGUF quantizer: F16 encoding, Q8_0 rounding, BF16 input and metadata arrays."""

from std.memory import bitcast
from std.memory.alloc import unsafe_alloc

from llamojo import gguf_load_from_file, llama_model_quantize, llama_model_quantize_default_params
from llamojo.backend.isa import bf16_to_f32, f16_to_f32
from llamojo.gguf import _append_string, _append_u32, _append_u64
from llamojo.quantize import encode_f16, quantize_q8_0_row
from llamojo.types import GGMLType, GGUFValueType


def test_encode_f16() raises:
    """ Every finite F16 value survives a round trip, and values in between go to the nearest one."""
    for h in range(65536):
        if (h >> 10) & 31 == 31:
            continue  # infinity, NaN
        var f = f16_to_f32(UInt16(h))
        if f16_to_f32(encode_f16(f)) != f:
            raise Error("encode_f16(" + String(f) + ") gives " + String(f16_to_f32(encode_f16(f))))
    for h in range(0, 0x7BFF):
        var a = f16_to_f32(UInt16(h))
        var b = f16_to_f32(UInt16(h + 1))
        if encode_f16(a + (b - a) * 0.75) != UInt16(h + 1) or encode_f16(a + (b - a) * 0.25) != UInt16(h):
            raise Error("encode_f16 does not round to nearest near " + String(a))
    print("  ✓ F16 encoding")


def test_q8_0_rounding() raises:
    """ Each value is within half a step of the original, down to tiny blocks."""
    var n = 64
    var src = unsafe_alloc[Float32](n)
    var dst = unsafe_alloc[UInt8](n // 32 * 34)
    var scales: List[Float32] = [1.0, 30.0, 0.01, 1e-3, 1e-4]
    for s in range(len(scales)):
        for i in range(n):
            src[unsafe_offset=i] = scales[s] * (Float32((i * 37 + 11) % 101) / 50.0 - 1.0)
        quantize_q8_0_row(src, dst, n)
        for b in range(n // 32):
            var p = dst.unsafe_offset(b * 34)
            var step = f16_to_f32(UInt16(p[unsafe_offset=0]) | UInt16(p[unsafe_offset=1]) << 8)
            for j in range(32):
                var q = Float32(Int(bitcast[DType.int8](p[unsafe_offset=2 + j])))
                var err = abs(q * step - src[unsafe_offset=b * 32 + j])
                # plus the rounding of the step itself to F16: 2^-11 of it, or 2^-25 for subnormal steps
                if err > 0.5 * step * 1.001 + abs(q) * max(step / 2048, 3e-8):
                    raise Error("Q8_0: error " + String(err) + " is more than half a step (" + String(step) + ")")
    src.unsafe_free()
    dst.unsafe_free()
    print("  ✓ Q8_0 rounds to nearest")


def test_bf16_input_and_bool_array() raises:
    """ A BF16 matrix is converted, not zeroed, and a BOOL array keeps one byte per element (Gemma 4's
    `sliding_window_pattern`)."""
    var h = List[UInt8]()
    _append_u32(h, 0x46554747)
    _append_u32(h, 3)
    _append_u64(h, 1)
    _append_u64(h, 3)
    _append_string(h, "general.architecture")
    _append_u32(h, GGUFValueType.STRING)
    _append_string(h, "test")
    _append_string(h, "test.pattern")
    _append_u32(h, GGUFValueType.ARRAY)
    _append_u32(h, GGUFValueType.BOOL)
    _append_u64(h, 5)
    var pattern: List[Int] = [1, 1, 0, 1, 0]
    for i in range(5):
        h.append(UInt8(pattern[i]))
    _append_string(h, "test.after")
    _append_u32(h, GGUFValueType.UINT32)
    _append_u32(h, 1234)
    _append_string(h, "w.weight")
    _append_u32(h, 2)
    _append_u64(h, 64)
    _append_u64(h, 16)
    _append_u32(h, GGMLType.BF16)
    _append_u64(h, 0)
    while len(h) % 32 != 0:
        h.append(0)
    var want = List[Float32]()
    for i in range(64 * 16):
        var bits = UInt16(bitcast[DType.uint32](Float32((i * 29) % 211) / 64.0 - 1.5) >> 16)
        want.append(bf16_to_f32(bits))
        h.append(UInt8(bits & 0xFF))
        h.append(UInt8(bits >> 8))
    with open("/tmp/llamojo_test_quantize_src.gguf", "w") as f:
        f.write_bytes(h)

    for type in [GGMLType.Q8_0, GGMLType.F16, GGMLType.F32]:
        var params = llama_model_quantize_default_params()
        params.ftype = type
        if llama_model_quantize("/tmp/llamojo_test_quantize_src.gguf", "/tmp/llamojo_test_quantize_dst.gguf", params) != 0:
            raise Error("llama_model_quantize failed")
        var g = gguf_load_from_file("/tmp/llamojo_test_quantize_dst.gguf")
        var arr = g.metadata["test.pattern"].int_arr.copy()
        if len(arr) != 5 or g.get_int("test.after", 0) != 1234:
            raise Error("metadata after a BOOL array is damaged")
        for i in range(5):
            if Int(arr[i]) != pattern[i]:
                raise Error("BOOL array element " + String(i) + " changed")
        var t = g.get_tensor("w.weight").copy()
        if t.dtype != type:
            raise Error("wrong output type")
        var worst: Float32 = 0
        for i in range(64 * 16):
            var got: Float32
            if type == GGMLType.Q8_0:
                var p = t.data_ptr.unsafe_offset(i // 32 * 34)
                var step = f16_to_f32(UInt16(p[unsafe_offset=0]) | UInt16(p[unsafe_offset=1]) << 8)
                got = step * Float32(Int(bitcast[DType.int8](p[unsafe_offset=2 + i % 32])))
            elif type == GGMLType.F16:
                got = f16_to_f32(t.data_ptr.unsafe_bitcast[UInt16]()[unsafe_offset=i])
            else:
                got = t.data_ptr.unsafe_bitcast[Float32]()[unsafe_offset=i]
            worst = max(worst, abs(got - want[i]))
        g.free()
        var limit: Float32 = 0.0085 if type == GGMLType.Q8_0 else 0.0  # half of 1.8 / 127, and F16 is exact here
        if worst > limit:
            raise Error("type " + String(type) + ": error " + String(worst) + ", allowed " + String(limit))
    print("  ✓ BF16 input and BOOL arrays")


def main() raises:
    print("Testing the GGUF quantizer...")
    var failed = List[String]()
    try:
        test_encode_f16()
    except e:
        failed.append(String(e))
    try:
        test_q8_0_rounding()
    except e:
        failed.append(String(e))
    try:
        test_bf16_input_and_bool_array()
    except e:
        failed.append(String(e))
    for i in range(len(failed)):
        print("  ✗", failed[i])
    if len(failed) > 0:
        raise Error(String(len(failed)) + " quantizer tests failed")
    print("All quantizer tests passed ✓")

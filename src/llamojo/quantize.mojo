""" Quantization Pipeline & GGUF Model Converter for llamojo.\n
Integrates:
- ggml's reference block quantizers (Q4_0, Q5_0, Q8_0, Q4_K, Q6_K)
- llama.h ABI:
  - llama_model_quantize
  - llama_model_quantize_default_params
- Rows quantized in parallel
- Pure Mojo zero-dependency GGUF v3 stream writer
"""

from max.algorithm import parallelize
from std.collections import List
from std.math import sqrt
from std.memory import Pointer, bitcast
from std.memory.alloc import unsafe_alloc

from .backend.isa import bf16_to_f32, f16_to_f32
from .types import (
    GGUF_MAGIC,
    GGUF_VERSION,
    GGUF_DEFAULT_ALIGNMENT,
    GGUFValueType,
    GGMLType,
    ggml_type_size_in_bytes,
    llama_model_quantize_params,
    null_ptr,
)
from .gguf import (
    GGUFContext,
    GGUFValue,
    gguf_load_from_file,
    align_offset,
    _append_u32,
    _append_u64,
    _append_f32,
    _append_string,
)

# ─── Half-precision Floating Point Encoder (IEEE 754) ─────────────────────────

@always_inline
def encode_f16(f: Float32) -> UInt16:
    """ Encode a Float32 value into IEEE 754 binary16 bits, rounding to nearest (ties to even)."""
    return bitcast[DType.uint16](f.cast[DType.float16]())

# ─── Block Quantizers ─────────────────────────────────────────────────────────
#
# Ports of ggml's `quantize_row_*_ref` (ggml-quants.c). Q4_0, Q5_0, Q4_K and Q6_K decode to exactly the same
# values; the bytes differ only where a scale is too small for F16 and becomes 0, which makes the stored values
# irrelevant (0 here). Each function handles one row on the calling thread; `llama_model_quantize` spreads the
# rows over the cores. A last block that is not full is completed with zeros.

comptime _F32Ptr = Pointer[Float32, MutUntrackedOrigin]
comptime _U8Ptr = Pointer[UInt8, MutUntrackedOrigin]
comptime _GROUP_MAX_EPS = Float32(1e-15)

@always_inline
def _nearest_int(v: Float32) -> Int:
    """ Nearest integer, ties to even. ggml adds 1.5 * 2^23 instead; the compiler would fuse that addition with the
    caller's multiplication, and ties (common in `_fit_scale_min`) would go the other way."""
    return Int(round(v))

@always_inline
def _store_f16(dst: _U8Ptr, v: Float32) -> Float32:
    """ Store `v` as F16 and return the value that a reader will see."""
    var h = encode_f16(v)
    dst[unsafe_offset=0] = UInt8(h & 0xFF)
    dst[unsafe_offset=1] = UInt8(h >> 8)
    return f16_to_f32(h)

def _quantize_blocks[block: def(_F32Ptr, _U8Ptr) thin -> None, size: Int, n_bytes: Int](
        src: _F32Ptr,
        dst: _U8Ptr,
        n_elements: Int,
    ):
    """ Apply `block` to each group of `size` values."""
    var full = n_elements // size
    for b in range(full):
        block(src.unsafe_offset(b * size), dst.unsafe_offset(b * n_bytes))
    var rest = n_elements - full * size
    if rest > 0:
        var tmp = unsafe_alloc[Float32](size)
        for i in range(size):
            tmp[unsafe_offset=i] = src[unsafe_offset=full * size + i] if i < rest else 0
        block(tmp, dst.unsafe_offset(full * n_bytes))
        tmp.unsafe_free()

@always_inline
def _largest(x: _F32Ptr, n: Int) -> Float32:
    """ The value with the largest magnitude, with its sign."""
    var top: Float32 = 0
    for i in range(n):
        if abs(x[unsafe_offset=i]) > abs(top):
            top = x[unsafe_offset=i]
    return top

def _q4_0_block(x: _F32Ptr, y: _U8Ptr):
    var d = _largest(x, 32) / -8
    var id = 1 / d if d != 0 else Float32(0)
    _ = _store_f16(y, d)
    for j in range(16):
        var a = min(15, Int(x[unsafe_offset=j] * id + 8.5))
        var b = min(15, Int(x[unsafe_offset=16 + j] * id + 8.5))
        y[unsafe_offset=2 + j] = UInt8(a | b << 4)

def _q5_0_block(x: _F32Ptr, y: _U8Ptr):
    var d = _largest(x, 32) / -16
    var id = 1 / d if d != 0 else Float32(0)
    _ = _store_f16(y, d)
    var qh = 0  # the fifth bit of each value
    for j in range(16):
        var a = min(31, Int(x[unsafe_offset=j] * id + 16.5))
        var b = min(31, Int(x[unsafe_offset=16 + j] * id + 16.5))
        y[unsafe_offset=6 + j] = UInt8((a & 15) | (b & 15) << 4)
        qh |= (a >> 4) << j | (b >> 4) << (j + 16)
    for i in range(4):
        y[unsafe_offset=2 + i] = UInt8((qh >> (8 * i)) & 0xFF)

def _q8_0_block(x: _F32Ptr, y: _U8Ptr):
    var amax = abs(_largest(x, 32))
    if amax == 0:
        amax = 1
    _ = _store_f16(y, amax / 127)
    var id = Float32(127) / amax
    for j in range(32):
        # Round to nearest: a plain cast truncates and doubles the worst error
        var v = x[unsafe_offset=j] * id
        var q = max(-128, min(127, Int(v + 0.5 if v >= 0 else v - 0.5)))
        y[unsafe_offset=2 + j] = UInt8(q & 0xFF)

def _fit_scale_min(x: _F32Ptr, mut min_out: Float32) -> Float32:
    """ Scale and offset for 32 values at 4 bits that minimize the weighted squared error
    (`make_qkx2_quants`). Values decode as `scale * q - min_out`."""
    comptime n = 32
    comptime nmax = 15
    var w = Array[Float32, n](fill=0)
    var sum_x2: Float32 = 0
    for i in range(n):
        sum_x2 += x[unsafe_offset=i] * x[unsafe_offset=i]
    var av_x = sqrt(sum_x2 / n)
    var low = x[unsafe_offset=0]
    var high = low
    var sum_w: Float32 = 0
    var sum_x: Float32 = 0
    for i in range(n):
        var v = x[unsafe_offset=i]
        low = min(low, v)
        high = max(high, v)
        w[i] = av_x + abs(v)
        sum_w += w[i]
        sum_x += w[i] * v
    low = min(low, 0)
    if high == low:
        min_out = -low
        return 0
    var range_ = high - low
    var iscale = nmax / range_
    var scale = 1 / iscale
    var best_min = low
    var best_error: Float32 = 0
    for i in range(n):
        var l = max(0, min(nmax, _nearest_int(iscale * (x[unsafe_offset=i] - low))))
        var diff = scale * Float32(l) + low - x[unsafe_offset=i]
        best_error += w[i] * (diff * diff)
    # ggml measures every candidate from the best offset so far, not from the smallest value
    for step in range(21):
        iscale = (Float32(-1.0) + Float32(0.1) * Float32(step) + nmax) / (high - best_min)
        var ls = Array[Float32, n](fill=0)
        var sum_l: Float32 = 0
        var sum_l2: Float32 = 0
        var sum_xl: Float32 = 0
        for i in range(n):
            var l = Float32(max(0, min(nmax, _nearest_int(iscale * (x[unsafe_offset=i] - best_min)))))
            ls[i] = l
            sum_l += w[i] * l
            sum_l2 += w[i] * l * l
            sum_xl += w[i] * l * x[unsafe_offset=i]
        var det = sum_w * sum_l2 - sum_l * sum_l
        if det > 0:
            var this_scale = (sum_w * sum_xl - sum_x * sum_l) / det
            var this_min = (sum_l2 * sum_x - sum_l * sum_xl) / det
            if this_min > 0:
                this_min = 0
                this_scale = sum_xl / sum_l2
            var error: Float32 = 0
            for i in range(n):
                var diff = this_scale * ls[i] + this_min - x[unsafe_offset=i]
                error += w[i] * (diff * diff)
            if error < best_error:
                best_error = error
                scale = this_scale
                best_min = this_min
    min_out = -best_min
    return scale

def _q4_k_block(x: _F32Ptr, y: _U8Ptr):
    """ 144 bytes: F16 scale, F16 offset scale, 12 bytes with eight 6-bit scales and offsets, 128 bytes of values."""
    var scales = Array[Float32, 8](fill=0)
    var mins = Array[Float32, 8](fill=0)
    var max_scale: Float32 = 0
    var max_min: Float32 = 0
    for j in range(8):
        var m: Float32 = 0
        scales[j] = _fit_scale_min(x.unsafe_offset(32 * j), m)
        mins[j] = m
        max_scale = max(max_scale, scales[j])
        max_min = max(max_min, m)
    var inv_scale = 63 / max_scale if max_scale > 0 else Float32(0)
    var inv_min = 63 / max_min if max_min > 0 else Float32(0)
    var d = _store_f16(y, max_scale / 63)
    var dmin = _store_f16(y.unsafe_offset(2), max_min / 63)
    var packed = Array[Int, 12](fill=0)
    for j in range(8):
        var ls = min(63, _nearest_int(inv_scale * scales[j]))
        var lm = min(63, _nearest_int(inv_min * mins[j]))
        if j < 4:
            packed[j] = ls
            packed[j + 4] = lm
        else:
            packed[j + 4] = (ls & 15) | (lm & 15) << 4
            packed[j - 4] |= (ls >> 4) << 6
            packed[j] |= (lm >> 4) << 6
        var step = d * Float32(ls)
        var offset = dmin * Float32(lm)
        for i in range(32):
            var q = 0
            if step != 0:
                q = max(0, min(15, _nearest_int((x[unsafe_offset=32 * j + i] + offset) / step)))
            # Sub-blocks 0 and 1 share 32 bytes: low half, high half
            var at = 16 + (j // 2) * 32 + i
            y[unsafe_offset=at] = UInt8(q) if j % 2 == 0 else y[unsafe_offset=at] | UInt8(q << 4)
    for i in range(12):
        y[unsafe_offset=4 + i] = UInt8(packed[i])

def _fit_scale(x: _F32Ptr) -> Float32:
    """ Scale for 16 values at 6 bits that minimizes the squared error weighted by x^2 (`make_qx_quants`)."""
    var top = _largest(x, 16)
    if abs(top) < _GROUP_MAX_EPS:
        return 0
    var scale: Float32 = 0
    var best: Float32 = 0
    for k in range(19):
        var shift = 0 if k == 0 else (k - 10 if k < 10 else k - 9)  # 0 first, then -9..-1, 1..9
        var iscale = -(32 + Float32(0.1) * Float32(shift)) / top
        var sumlx: Float32 = 0
        var suml2: Float32 = 0
        for i in range(16):
            var v = x[unsafe_offset=i]
            var l = Float32(max(-32, min(31, _nearest_int(iscale * v))))
            var w = v * v
            sumlx += w * v * l
            suml2 += w * l * l
        if k == 0:
            scale = sumlx / suml2 if suml2 != 0 else Float32(0)
            best = scale * sumlx
        elif suml2 > 0 and sumlx * sumlx > best * suml2:
            scale = sumlx / suml2
            best = scale * sumlx
    return scale

def _q6_k_block(x: _F32Ptr, y: _U8Ptr):
    """ 210 bytes: 128 bytes of low 4 bits, 64 of high 2 bits, sixteen 8-bit scales, F16 scale."""
    var scales = Array[Float32, 16](fill=0)
    var top: Float32 = 0
    for j in range(16):
        scales[j] = _fit_scale(x.unsafe_offset(16 * j))
        if abs(scales[j]) > abs(top):
            top = scales[j]
    for i in range(210):
        y[unsafe_offset=i] = 0
    if abs(top) < _GROUP_MAX_EPS:
        return
    var iscale = -128 / top
    var d = _store_f16(y.unsafe_offset(208), 1 / iscale)
    for j in range(16):
        var s = min(127, _nearest_int(iscale * scales[j]))
        y[unsafe_offset=192 + j] = UInt8(s & 0xFF)
        var step = d * Float32(s)
        for i in range(16):
            var q = 0
            if step != 0:
                q = max(-32, min(31, _nearest_int(x[unsafe_offset=16 * j + i] / step))) + 32
            # Each half has 128 values in four groups of 32: groups 0 and 2 share bytes, and so do 1 and 3
            var v = 16 * j + i
            var half = v // 128
            var group = v % 128 // 32
            var col = v % 32
            var lo = half * 64 + (group % 2) * 32 + col
            y[unsafe_offset=lo] |= UInt8((q & 15) << (4 * (group // 2)))
            y[unsafe_offset=128 + half * 32 + col] |= UInt8((q >> 4) << (2 * group))

def quantize_q4_0_row(src: _F32Ptr, dst: _U8Ptr, n_elements: Int):
    """ Quantize a row to Q4_0 blocks (18 bytes per 32 elements)."""
    _quantize_blocks[_q4_0_block, 32, 18](src, dst, n_elements)

def quantize_q5_0_row(src: _F32Ptr, dst: _U8Ptr, n_elements: Int):
    """ Quantize a row to Q5_0 blocks (22 bytes per 32 elements)."""
    _quantize_blocks[_q5_0_block, 32, 22](src, dst, n_elements)

def quantize_q8_0_row(src: _F32Ptr, dst: _U8Ptr, n_elements: Int):
    """ Quantize a row to Q8_0 blocks (34 bytes per 32 elements)."""
    _quantize_blocks[_q8_0_block, 32, 34](src, dst, n_elements)

def quantize_q4_k_row(src: _F32Ptr, dst: _U8Ptr, n_elements: Int):
    """ Quantize a row to Q4_K super-blocks (144 bytes per 256 elements)."""
    _quantize_blocks[_q4_k_block, 256, 144](src, dst, n_elements)

def quantize_q6_k_row(src: _F32Ptr, dst: _U8Ptr, n_elements: Int):
    """ Quantize a row to Q6_K super-blocks (210 bytes per 256 elements)."""
    _quantize_blocks[_q6_k_block, 256, 210](src, dst, n_elements)

# ─── GGUF Metadata & Tensor Serialization Helpers ──────────────────────────

@always_inline
def _append_u8(mut buf: List[UInt8], v: UInt8):
    """ Append a single unsigned byte to `buf`."""
    buf.append(v)

@always_inline
def _append_i8(mut buf: List[UInt8], v: Int8):
    """ Append a signed 8-bit integer to `buf`."""
    buf.append(UInt8(bitcast[DType.uint8](v)))

@always_inline
def _append_u16(mut buf: List[UInt8], v: UInt16):
    """ Append a little-endian uint16 to `buf`."""
    buf.append(UInt8(v & 0xFF))
    buf.append(UInt8((v >> 8) & 0xFF))

@always_inline
def _append_i16(mut buf: List[UInt8], v: Int16):
    """ Append a little-endian int16 to `buf`."""
    _append_u16(buf, bitcast[DType.uint16](v))

@always_inline
def _append_i32(mut buf: List[UInt8], v: Int32):
    """ Append a little-endian int32 to `buf`."""
    _append_u32(buf, bitcast[DType.uint32](v))

@always_inline
def _append_i64(mut buf: List[UInt8], v: Int64):
    """ Append a little-endian int64 to `buf`."""
    _append_u64(buf, bitcast[DType.uint64](v))

@always_inline
def _append_f64(mut buf: List[UInt8], v: Float64):
    """ Append a little-endian IEEE 754 float64 to `buf`."""
    _append_u64(buf, bitcast[DType.uint64](v))

def _serialize_gguf_value(mut buf: List[UInt8], v: GGUFValue):
    """ Serialize a typed `GGUFValue` metadata entry into `buf`."""
    var vt = v.vtype
    _append_u32(buf, vt)
    if vt == GGUFValueType.UINT8:
        _append_u8(buf, UInt8(v.int_val & 0xFF))
    elif vt == GGUFValueType.INT8:
        _append_i8(buf, Int8(v.int_val & 0xFF))
    elif vt == GGUFValueType.UINT16:
        _append_u16(buf, UInt16(v.int_val & 0xFFFF))
    elif vt == GGUFValueType.INT16:
        _append_i16(buf, Int16(v.int_val & 0xFFFF))
    elif vt == GGUFValueType.UINT32:
        _append_u32(buf, UInt32(v.int_val & 0xFFFFFFFF))
    elif vt == GGUFValueType.INT32:
        _append_i32(buf, Int32(v.int_val & 0xFFFFFFFF))
    elif vt == GGUFValueType.FLOAT32:
        _append_f32(buf, Float32(v.float_val))
    elif vt == GGUFValueType.BOOL:
        _append_u8(buf, UInt8(1) if v.bool_val else UInt8(0))
    elif vt == GGUFValueType.STRING:
        _append_string(buf, v.str_val)
    elif vt == GGUFValueType.UINT64:
        _append_u64(buf, UInt64(v.int_val))
    elif vt == GGUFValueType.INT64:
        _append_i64(buf, v.int_val)
    elif vt == GGUFValueType.FLOAT64:
        _append_f64(buf, v.float_val)
    elif vt == GGUFValueType.ARRAY:
        var at = v.arr_type
        _append_u32(buf, at)
        if at == GGUFValueType.STRING:
            var n = len(v.str_arr)
            _append_u64(buf, UInt64(n))
            for i in range(n):
                _append_string(buf, v.str_arr[i])
        elif at == GGUFValueType.FLOAT32:
            var n = len(v.float_arr)
            _append_u64(buf, UInt64(n))
            for i in range(n):
                _append_f32(buf, v.float_arr[i])
        else:
            var n = len(v.int_arr)
            _append_u64(buf, UInt64(n))
            for i in range(n):
                if at == GGUFValueType.INT32:
                    _append_i32(buf, Int32(v.int_arr[i]))
                elif at == GGUFValueType.UINT32:
                    _append_u32(buf, UInt32(v.int_arr[i]))
                elif at == GGUFValueType.INT16:
                    _append_i16(buf, Int16(v.int_arr[i]))
                elif at == GGUFValueType.UINT16:
                    _append_u16(buf, UInt16(v.int_arr[i]))
                elif at == GGUFValueType.INT8:
                    _append_i8(buf, Int8(v.int_arr[i]))
                elif at == GGUFValueType.UINT8 or at == GGUFValueType.BOOL:
                    _append_u8(buf, UInt8(v.int_arr[i]))
                else:
                    _append_i64(buf, v.int_arr[i])

# ─── Public llama_model_quantize API ─────────────────────────────────────────

def llama_model_quantize(
        fname_inp: String,
        fname_out: String,
        params: llama_model_quantize_params,
    ) -> Int32:
    """ Stream-read GGUF model `fname_inp`, quantize target tensor matrices
    to requested `ftype`, preserve complete metadata key-value dictionary,
    and serialize new spec-compliant GGUF v3 file to `fname_out`.
    """
    try:
        var gguf = gguf_load_from_file(fname_inp)
        var target_qt = params.ftype
        if target_qt not in (
            GGMLType.F32, GGMLType.F16, GGMLType.Q8_0, GGMLType.Q6_K, GGMLType.Q5_0, GGMLType.Q4_K, GGMLType.Q4_0
        ):
            raise Error("no quantizer for type " + String(target_qt))
        print("Quantizing", fname_inp, "->", fname_out, "[target ftype =", target_qt, "]")

        # 1. Prepare Metadata Dictionary
        var n_orig_kv = len(gguf.metadata)
        var has_file_type = False
        var has_quant_version = False

        for item in gguf.metadata.items():
            if item.key == "general.file_type":
                has_file_type = True
            elif item.key == "general.quantization_version":
                has_quant_version = True

        var n_metadata = UInt64(n_orig_kv)
        if not has_file_type:
            n_metadata += 1
        if not has_quant_version:
            n_metadata += 1

        var n_tensors = UInt64(len(gguf.tensors))

        # 2. Build In-Memory Header and Metadata Byte Stream
        var meta_buf = List[UInt8]()
        _append_u32(meta_buf, GGUF_MAGIC)
        _append_u32(meta_buf, GGUF_VERSION)
        _append_u64(meta_buf, n_tensors)
        _append_u64(meta_buf, n_metadata)

        for item in gguf.metadata.items():
            _append_string(meta_buf, item.key)
            if item.key == "general.file_type":
                _serialize_gguf_value(meta_buf, GGUFValue.from_int(GGUFValueType.UINT32, Int64(target_qt)))
            elif item.key == "general.quantization_version":
                _serialize_gguf_value(meta_buf, GGUFValue.from_int(GGUFValueType.UINT32, Int64(2)))
            else:
                _serialize_gguf_value(meta_buf, item.value)

        if not has_file_type:
            _append_string(meta_buf, "general.file_type")
            _serialize_gguf_value(meta_buf, GGUFValue.from_int(GGUFValueType.UINT32, Int64(target_qt)))

        if not has_quant_version:
            _append_string(meta_buf, "general.quantization_version")
            _serialize_gguf_value(meta_buf, GGUFValue.from_int(GGUFValueType.UINT32, Int64(2)))

        # 3. Calculate Quantized Tensor Offsets & Total File Size
        var alignment = GGUF_DEFAULT_ALIGNMENT
        var tensor_out_types = List[UInt32]()
        var tensor_out_bytes = List[UInt64]()
        var tensor_out_offsets = List[UInt64]()

        var cur_tensor_data_offset: UInt64 = 0

        for i in range(len(gguf.tensors)):
            var ti = gguf.tensors[i].copy()
            var n_elements: Int = 1
            for d in range(ti.n_dims):
                n_elements *= Int(ti.dims[d])

            # Determine whether to quantize (only 2D/3D weight matrices >= 512 elements)
            var do_quant = (ti.n_dims >= 2) and (n_elements >= 512) and (ti.dtype == GGMLType.F32 or ti.dtype == GGMLType.F16 or ti.dtype == GGMLType.BF16)
            if ti.dtype != GGMLType.F32 and ti.dtype != GGMLType.F16 and ti.dtype != GGMLType.BF16:
                raise Error("cannot quantize " + ti.name + ": its type is " + String(ti.dtype) + ", not F32, F16 or BF16")
            var row_cols = Int(ti.dims[0]) if (ti.n_dims >= 1 and ti.dims[0] > 0) else n_elements
            var n_rows = n_elements // row_cols if row_cols > 0 else 1
            var out_type = GGMLType.F32 if ti.dtype == GGMLType.BF16 else ti.dtype
            if do_quant:
                if ti.name == "token_embd.weight" and (
                    params.token_embedding_type == GGMLType.Q8_0
                    or params.token_embedding_type == GGMLType.F16
                    or params.token_embedding_type == GGMLType.F32
                ):
                    if params.token_embedding_type == GGMLType.Q8_0 and (row_cols % 32 != 0):
                        out_type = GGMLType.F32
                    else:
                        out_type = params.token_embedding_type
                elif (target_qt == GGMLType.Q4_K or target_qt == GGMLType.Q6_K) and (row_cols % 256 != 0):
                    out_type = GGMLType.Q5_0 if (row_cols % 32 == 0) else GGMLType.F32
                elif (target_qt == GGMLType.Q4_0 or target_qt == GGMLType.Q5_0 or target_qt == GGMLType.Q8_0) and (row_cols % 32 != 0):
                    out_type = GGMLType.F32
                else:
                    out_type = target_qt

            var bpr: Int
            if out_type == GGMLType.Q4_0:
                bpr = ((row_cols + 31) // 32) * 18
            elif out_type == GGMLType.Q5_0:
                bpr = ((row_cols + 31) // 32) * 22
            elif out_type == GGMLType.Q8_0:
                bpr = ((row_cols + 31) // 32) * 34
            elif out_type == GGMLType.Q4_K:
                bpr = ((row_cols + 255) // 256) * 144
            elif out_type == GGMLType.Q6_K:
                bpr = ((row_cols + 255) // 256) * 210
            elif out_type == GGMLType.F16:
                bpr = row_cols * 2
            else:
                bpr = row_cols * 4
            var q_bytes = n_rows * bpr

            var aligned_off = align_offset(cur_tensor_data_offset, alignment)
            tensor_out_types.append(out_type)
            tensor_out_bytes.append(UInt64(q_bytes))
            tensor_out_offsets.append(aligned_off)
            cur_tensor_data_offset = aligned_off + UInt64(q_bytes)

        # 4. Append Tensor Metadata Descriptors
        for i in range(len(gguf.tensors)):
            var ti = gguf.tensors[i].copy()
            _append_string(meta_buf, ti.name)
            _append_u32(meta_buf, UInt32(ti.n_dims))
            for d in range(ti.n_dims):
                _append_u64(meta_buf, ti.dims[d])
            _append_u32(meta_buf, tensor_out_types[i])
            _append_u64(meta_buf, tensor_out_offsets[i])

        # 5. Align to Tensor Data Start Boundary
        var meta_aligned_start = align_offset(UInt64(len(meta_buf)), alignment)
        while UInt64(len(meta_buf)) < meta_aligned_start:
            meta_buf.append(UInt8(0))

        # 6. Stream Out Serialized GGUF File
        with open(fname_out, "w") as f:
            f.write_bytes(meta_buf)

            # Stream Quantized Tensor Payloads
            var written_payload_offset: UInt64 = 0

            for i in range(len(gguf.tensors)):
                var ti = gguf.tensors[i].copy()
                var target_off = tensor_out_offsets[i]
                var q_bytes = Int(tensor_out_bytes[i])
                var out_type = tensor_out_types[i]

                # Padding up to target aligned tensor offset
                if written_payload_offset < target_off:
                    var pad_len = Int(target_off - written_payload_offset)
                    var pad_buf = List[UInt8]()
                    for _ in range(pad_len):
                        pad_buf.append(UInt8(0))
                    f.write_bytes(pad_buf)
                    written_payload_offset = target_off

                var n_elements: Int = 1
                for d in range(ti.n_dims):
                    n_elements *= Int(ti.dims[d])

                # Extract source float array
                var f32_buf = unsafe_alloc[Float32](n_elements)
                if ti.dtype == GGMLType.F32:
                    var src_f32 = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(ti.data_ptr))
                    for e in range(n_elements):
                        f32_buf[unsafe_offset=e] = src_f32[unsafe_offset=e]
                elif ti.dtype == GGMLType.F16:
                    var src_u16 = Pointer[UInt16, MutUntrackedOrigin](unsafe_from_address=Int(ti.data_ptr))
                    for e in range(n_elements):
                        f32_buf[unsafe_offset=e] = f16_to_f32(src_u16[unsafe_offset=e])
                else:  # BF16: other types were refused above
                    var src_u16 = Pointer[UInt16, MutUntrackedOrigin](unsafe_from_address=Int(ti.data_ptr))
                    for e in range(n_elements):
                        f32_buf[unsafe_offset=e] = bf16_to_f32(src_u16[unsafe_offset=e])

                # Quantize into payload buffer row-by-row
                var q_buf = unsafe_alloc[UInt8](q_bytes)
                for b in range(q_bytes):
                    q_buf[unsafe_offset=b] = UInt8(0)

                var row_cols = Int(ti.dims[0]) if (ti.n_dims >= 1 and ti.dims[0] > 0) else n_elements
                var n_rows = n_elements // row_cols if row_cols > 0 else 1
                var bpr = q_bytes // n_rows if n_rows > 0 else q_bytes

                def quantize_one_row(r: Int) {imm}:
                    var row_src = f32_buf.unsafe_offset(r * row_cols)
                    var row_dst = q_buf.unsafe_offset(r * bpr)
                    if out_type == GGMLType.Q4_0:
                        quantize_q4_0_row(row_src, row_dst, row_cols)
                    elif out_type == GGMLType.Q5_0:
                        quantize_q5_0_row(row_src, row_dst, row_cols)
                    elif out_type == GGMLType.Q8_0:
                        quantize_q8_0_row(row_src, row_dst, row_cols)
                    elif out_type == GGMLType.Q4_K:
                        quantize_q4_k_row(row_src, row_dst, row_cols)
                    elif out_type == GGMLType.Q6_K:
                        quantize_q6_k_row(row_src, row_dst, row_cols)
                    elif out_type == GGMLType.F16:
                        var p_u16 = row_dst.unsafe_bitcast[UInt16]()
                        for e in range(row_cols):
                            p_u16[unsafe_offset=e] = encode_f16(row_src[unsafe_offset=e])
                    else:
                        var p_f32 = row_dst.unsafe_bitcast[Float32]()
                        for e in range(row_cols):
                            p_f32[unsafe_offset=e] = row_src[unsafe_offset=e]

                parallelize(quantize_one_row, n_rows)

                # Write tensor binary payload
                f.write(String(unsafe_from_utf8=Span(unsafe_ptr=q_buf, length=q_bytes)))
                written_payload_offset += UInt64(q_bytes)

                f32_buf.unsafe_free()
                q_buf.unsafe_free()

        print("Successfully generated quantized model with full metadata:", fname_out)
        return 0
    except e:
        print("Error during quantization:", String(e))
        return 1

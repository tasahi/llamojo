#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ -z "${MOJO_BIN:-}" ]; then
    if [ -x "bin/mojo" ]; then
        MOJO_BIN="bin/mojo"
    else
        MOJO_BIN="mojo"
    fi
fi
INCLUDE_FLAGS="-I src -I vendor/llama2.mojo -I vendor/MojoLlama/src"

TESTS=(
    "tests/test_gguf.mojo"
    "tests/test_quantize.mojo"
    "tests/test_llama_api.mojo"
    "tests/test_kernels.mojo"
    "tests/test_gemm_quant.mojo"
    "tests/test_context_decode.mojo"
    "tests/test_context_views.mojo"
    "tests/test_vocab_sampler.mojo"
    "tests/test_gemma3.mojo"
    "tests/test_gemma4_batch.mojo"
    "tests/test_lora.mojo"
    "tests/test_grammar.mojo"
    "tests/test_moe.mojo"
    "tests/test_micro_arch.mojo"
    "tests/test_whisper_phase1.mojo"
    "tests/test_whisper_phase2.mojo"
    "tests/test_whisper_phase3.mojo"
    "tests/test_whisper_phase4.mojo"
    "tests/test_whisper_phase5.mojo"
    "tests/test_gemma4_audio_phase1.mojo"
    "tests/test_gemma4_audio_phase2.mojo"
    "tests/test_gemma4_audio_phase3.mojo"
    "tests/test_gemma4_audio_phase4.mojo"
    "tests/test_gemma4_audio_phase5.mojo"
    "tests/test_gemma4_audio_phase6.mojo"
    "tests/test_timestral_phase1.mojo"
    "tests/test_timestral_phase2.mojo"
    "tests/test_timestral_phase3.mojo"
    "tests/test_timestral_phase4.mojo"
    "tests/test_timestral_phase5.mojo"
    "tests/test_timestral_quant.mojo"
    "tests/test_timestral_categorical.mojo"
    "tests/test_timestral_parallel.mojo"
    "tests/test_timesfm_phase1.mojo"
    "tests/test_timesfm_phase2.mojo"
    "tests/test_timesfm_phase3.mojo"
    "tests/test_timesfm_phase4.mojo"
)

echo "============================================================"
echo "Running llamojo Test Suite (Phases 1 - 6)"
echo "============================================================"

for test in "${TESTS[@]}"; do
    echo ""
    echo ">>> Running $test..."
    "$MOJO_BIN" $INCLUDE_FLAGS "$test"
done

if command -v gcc >/dev/null 2>&1 && [ -f "build/libllamojo.so" ]; then
    echo ""
    echo ">>> Running tests/test_c_abi.c against build/libllamojo.so..."
    MODULAR_LIB_DIR=""
    if command -v python >/dev/null 2>&1; then
        MODULAR_LIB_DIR="$(python -c "import pathlib, sysconfig; p = pathlib.Path(sysconfig.get_paths()['purelib']) / 'modular' / 'lib'; print(p if p.is_dir() else '')" 2>/dev/null || true)"
    fi
    RPATH_FLAGS=(-Wl,-rpath,"$SCRIPT_DIR/build")
    if [ -n "$MODULAR_LIB_DIR" ]; then
        RPATH_FLAGS+=(-Wl,-rpath,"$MODULAR_LIB_DIR")
    fi
    gcc tests/test_c_abi.c -Lbuild -lllamojo "${RPATH_FLAGS[@]}" -o tests/test_c_abi_bin
    ./tests/test_c_abi_bin
    rm -f tests/test_c_abi_bin
fi

if command -v python >/dev/null 2>&1; then
    echo ""
    echo ">>> Running Python Zero-Copy Views, Hugging Face Compat & Safetensors Interop Test Suites..."
    PYTHONPATH=python python -m unittest tests.test_python_views tests.test_python_hf_compat tests.test_safetensors_interop tests.test_lqm_registry tests.test_timestral_forecast tests.test_timesfm_forecast -v
fi

echo ""
echo "============================================================"
echo "All llamojo tests passed! ✓"
echo "============================================================"

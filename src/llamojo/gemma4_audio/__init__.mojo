""" Gemma 4 E2B (`gemma4a`) Pure-Mojo Audio Package."""

from .frontend import (
    GEMMA4_AUDIO_SAMPLE_RATE,
    GEMMA4_AUDIO_N_MEL,
    GEMMA4_AUDIO_N_FFT,
    GEMMA4_AUDIO_N_FFT_BINS,
    GEMMA4_AUDIO_WINDOW_LEN,
    GEMMA4_AUDIO_HOP_LENGTH,
    GEMMA4_AUDIO_PAD_LEFT,
    GEMMA4_AUDIO_CHUNK_SECONDS,
    GEMMA4_AUDIO_CHUNK_SAMPLES,
    GEMMA4_AUDIO_MEL_FLOOR,
    Gemma4AudioMel,
    Gemma4AudioFrontendCache,
    gemma4_dft_512,
    gemma4_fft_512,
    gemma4_audio_pt_frames,
    gemma4_audio_n_tokens_for_frames,
    gemma4_audio_chunk_mel,
    gemma4_audio_preprocess,
    gemma4_audio_preprocess_wav,
)
from .mmproj import (
    GEMMA4_AUDIO_FLT_MAX,
    GEMMA4_AUDIO_NORM_EPS,
    Gemma4AudioClampInfo,
    Gemma4AudioTensor,
    Gemma4AudioConfig,
    Gemma4AudioLayerWeights,
    Gemma4AudioMmproj,
    gemma4_audio_load_mmproj,
)
from .conformer import (
    Gemma4AudioEmbeddings,
    gemma4_clippable_matmul,
    gemma4_sinusoidal_rpe,
    gemma4_audio_encode,
)
from .conformer import (
    Gemma4AudioEmbeddings,
    gemma4_clippable_matmul,
    gemma4_sinusoidal_rpe,
    gemma4_audio_encode,
)

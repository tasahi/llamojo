""" High-level Python wrapper for Gemma 4 E2B (`gemma4a`) Audio Transcription (`libllamojo.so`)."""

from __future__ import annotations

import ctypes
import os
from typing import List, Union

from ._lib import get_lib
from .whisper import _resolve_path


class Gemma4AudioTranscriber:
    """ Pure-Mojo Gemma 4 E2B audio transcriber backed by `libllamojo.so`."""

    def __init__( self,
            model_path: Union[str, os.PathLike],
            mmproj_path: Union[str, os.PathLike],
            n_ctx: int = 2048,
            n_threads: int = 0,
        ) -> None:
        """ Initialize the Gemma 4 audio context from text model and mmproj GGUF paths."""
        self._lib = get_lib()
        if not hasattr(self._lib, "gemma4_audio_init_from_file"):
            raise RuntimeError(
                "Loaded libllamojo.so does not export gemma4_audio_init_from_file; rebuild shared library."
            )
        m_path = _resolve_path(model_path).encode("utf-8")
        mm_path = _resolve_path(mmproj_path).encode("utf-8")
        self._ctx = self._lib.gemma4_audio_init_from_file(
            m_path, mm_path, int(n_ctx), int(n_threads)
        )
        if not self._ctx:
            raise RuntimeError(
                f"Failed to initialize Gemma4AudioContext (model={model_path}, mmproj={mmproj_path})"
            )

    def encode_wav( self,
            wav_path: Union[str, os.PathLike],
            max_tokens: int = 1024,
            dim: int = 1536,
        ) -> List[float]:
        """ Encode a 16 kHz `.wav` file into flattened `[n_tokens, dim]` float embeddings."""
        if not self._ctx:
            raise RuntimeError("Gemma4AudioTranscriber is closed")
        w_path = _resolve_path(wav_path).encode("utf-8")
        cap = int(max_tokens) * int(dim)
        buf = (ctypes.c_float * cap)()
        n_tok = self._lib.gemma4_audio_encode_wav(self._ctx, w_path, buf, cap)
        if n_tok < 0:
            raise RuntimeError(f"gemma4_audio_encode_wav failed with code {n_tok}")
        return [buf[i] for i in range(n_tok * int(dim))]

    def transcribe_wav( self,
            wav_path: Union[str, os.PathLike],
            prompt: str = "",
            language: str = "",
            max_tokens: int = 256,
            buf_size: int = 65536,
        ) -> str:
        """ Transcribe a 16 kHz `.wav` file using Gemma 4 E2B."""
        if not self._ctx:
            raise RuntimeError("Gemma4AudioTranscriber is closed")
        w_path = _resolve_path(wav_path).encode("utf-8")
        p_bytes = prompt.encode("utf-8")
        l_bytes = language.encode("utf-8")
        out_buf = ctypes.create_string_buffer(int(buf_size))
        n_bytes = self._lib.gemma4_audio_transcribe_wav(
            self._ctx, w_path, p_bytes, l_bytes, int(max_tokens), out_buf, int(buf_size)
        )
        if n_bytes < 0:
            raise RuntimeError(f"gemma4_audio_transcribe_wav failed with code {n_bytes}")
        return out_buf.raw[:n_bytes].decode("utf-8", errors="replace")

    def close(self) -> None:
        """ Release the native Gemma 4 audio context if open."""
        if getattr(self, "_ctx", None):
            self._lib.gemma4_audio_free(self._ctx)
            self._ctx = None

    def __enter__(self) -> "Gemma4AudioTranscriber":
        """ Enter context manager returning this transcriber."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """ Exit context manager and release native resources."""
        self.close()

    def __del__(self) -> None:
        """ Destructor ensuring native resources are released."""
        self.close()

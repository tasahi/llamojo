""" High-level Python wrapper for the llamojo TimesFM 2.5 engine (`libllamojo.so`)."""

from __future__ import annotations

import ctypes
import os
from typing import Any, Optional, Union

from ._lib import get_lib
from .lqm import BaseQuantitativeForecaster, lqm_registry

try:
    import numpy as np
except ImportError:
    np = None


def _fit_predict_ridge(
        x_hist: Any,
        y_hist: Any,
        x_fut: Any,
        ridge_alpha: float = 1.0,
    ) -> tuple[Any, Any]:
    """ Fit standardized ridge regression on `(x_hist, y_hist)` and predict `(x_hist, x_fut)`."""
    obs = np.isfinite(y_hist)
    if int(np.sum(obs)) < 2:
        return np.zeros_like(y_hist, dtype=np.float32), np.zeros(x_fut.shape[0], dtype=np.float32)

    xh = np.where(np.isfinite(x_hist), x_hist, 0.0).astype(np.float64)
    xf = np.where(np.isfinite(x_fut), x_fut, 0.0).astype(np.float64)
    yh = y_hist[obs].astype(np.float64)
    xh_obs = xh[obs]

    y_mean = float(np.mean(yh))
    y_c = yh - y_mean
    x_mean = np.mean(xh_obs, axis=0)
    x_std = np.std(xh_obs, axis=0)
    x_std = np.where(x_std > 1e-6, x_std, 1.0)

    x_obs_s = (xh_obs - x_mean) / x_std
    k_dim = x_obs_s.shape[1]
    gram = x_obs_s.T @ x_obs_s + float(ridge_alpha) * np.eye(k_dim, dtype=np.float64)
    rhs = x_obs_s.T @ y_c
    try:
        w = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        w, _, _, _ = np.linalg.lstsq(gram, rhs, rcond=None)

    y_hat_hist = y_mean + ((xh - x_mean) / x_std) @ w
    y_hat_fut = y_mean + ((xf - x_mean) / x_std) @ w
    return y_hat_hist.astype(np.float32), y_hat_fut.astype(np.float32)


class TimesFMForecast:
    """ Forecast output container for TimesFM 2.5 (`(batch_size, horizon, n_channels)`)."""

    def __init__(
            self,
            lib: ctypes.CDLL,
            handle: ctypes.c_void_p,
            shape: tuple[int, int, int],
            offset_add: Optional[Any] = None,
        ):
        """ Wrap a native TimesFM forecast handle with its shape metadata."""
        self._lib = lib
        self._handle = handle
        self.shape = shape
        self._offset_add = offset_add

    def close(self) -> None:
        """ Free the native TimesFM forecast handle."""
        if hasattr(self, "_handle") and self._handle:
            self._lib.llamojo_timesfm_forecast_free(self._handle)
            self._handle = None

    def __del__(self) -> None:
        """ Free the native TimesFM forecast handle on garbage collection."""
        self.close()

    @property
    def data(self) -> Any:
        """ Return a contiguous `(batch_size, horizon, n_channels)` numpy array copy."""
        if np is None:
            raise ImportError("numpy is required to extract TimesFM forecast arrays.")
        ptr = self._lib.llamojo_timesfm_forecast_get_data(self._handle)
        total_size = 1
        for dim in self.shape:
            total_size *= dim
        arr = np.ctypeslib.as_array(ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float)), shape=(total_size,))
        out = arr.reshape(self.shape).copy()
        if self._offset_add is not None:
            out = out + self._offset_add
        return out

    @property
    def point(self) -> Any:
        """ Return the point forecast (channel 0) of shape `(batch_size, horizon)`."""
        return self.data[..., 0]

    @property
    def median(self) -> Any:
        """ Return the median forecast (`q = 0.50`, channel `1 + (n_channels - 1) // 2`)."""
        d = self.data
        mid = 1 + ((d.shape[-1] - 1) // 2)
        return d[..., mid]

    def quantile(self, q: float) -> Any:
        """ Return or linearly interpolate the forecast at probability level `q`."""
        if np is None:
            raise ImportError("numpy is required for quantile extraction.")
        b, h, _ = self.shape
        out = np.empty((b, h), dtype=np.float32)
        for bi in range(b):
            for hi in range(h):
                out[bi, hi] = self._lib.llamojo_timesfm_forecast_quantile(
                    self._handle, bi, hi, ctypes.c_float(q)
                )
        if self._offset_add is not None:
            out = out + self._offset_add[..., 0]
        return out


class TimesFM(BaseQuantitativeForecaster):
    """ High-level Python wrapper for the llamojo TimesFM 2.5 time-series foundation model."""

    def __init__(self, model_path: Union[str, os.PathLike], max_patches: int = 128):
        """ Load a TimesFM 2.5 GGUF model and configure native inference capacity."""
        self._lib = get_lib()
        self._setup_c_signatures()

        path_str = str(model_path).encode("utf-8")
        self._handle = self._lib.llamojo_timesfm_load(path_str, ctypes.c_int32(max_patches))
        if not self._handle:
            raise RuntimeError(f"Failed to load TimesFM model from {model_path}")

    def close(self) -> None:
        """ Free the native TimesFM model handle."""
        if hasattr(self, "_handle") and self._handle:
            self._lib.llamojo_timesfm_free(self._handle)
            self._handle = None

    def __del__(self) -> None:
        """ Free the native TimesFM model handle on garbage collection."""
        self.close()

    def _setup_c_signatures(self) -> None:
        """ Configure ctypes argument and return types for TimesFM C-ABI functions."""
        self._lib.llamojo_timesfm_load.argtypes = [ctypes.c_char_p, ctypes.c_int32]
        self._lib.llamojo_timesfm_load.restype = ctypes.c_void_p

        self._lib.llamojo_timesfm_free.argtypes = [ctypes.c_void_p]
        self._lib.llamojo_timesfm_free.restype = None

        self._lib.llamojo_timesfm_forecast.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        self._lib.llamojo_timesfm_forecast.restype = ctypes.c_void_p

        self._lib.llamojo_timesfm_forecast_free.argtypes = [ctypes.c_void_p]
        self._lib.llamojo_timesfm_forecast_free.restype = None

        self._lib.llamojo_timesfm_forecast_get_data.argtypes = [ctypes.c_void_p]
        self._lib.llamojo_timesfm_forecast_get_data.restype = ctypes.POINTER(ctypes.c_float)

        self._lib.llamojo_timesfm_forecast_n_channels.argtypes = [ctypes.c_void_p]
        self._lib.llamojo_timesfm_forecast_n_channels.restype = ctypes.c_int32

        self._lib.llamojo_timesfm_forecast_point.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32
        ]
        self._lib.llamojo_timesfm_forecast_point.restype = ctypes.c_float

        self._lib.llamojo_timesfm_forecast_quantile.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_float
        ]
        self._lib.llamojo_timesfm_forecast_quantile.restype = ctypes.c_float

        self._lib.llamojo_timesfm_impute.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.c_int32
        ]
        self._lib.llamojo_timesfm_impute.restype = ctypes.c_int32

    def forecast( self,
            context: Any,
            prediction_length: int = 128,
            past_covariates: Optional[Any] = None,
            known_covariates: Optional[Any] = None,
            ridge_alpha: float = 1.0,
        ) -> TimesFMForecast:
        """ Run zero-shot forecast on `context` with optional XReg ridge covariate adjustment."""
        if np is None:
            raise ImportError("numpy is required for TimesFM forecasting.")

        arr = np.ascontiguousarray(context, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim == 3 and arr.shape[1] == 1:
            arr = arr.reshape(arr.shape[0], arr.shape[2])

        batch_size, t_context = arr.shape
        cov_blocks: list[Any] = []

        if known_covariates is not None:
            kc = np.ascontiguousarray(known_covariates, dtype=np.float32)
            if kc.ndim == 1:
                kc = kc.reshape(1, 1, -1)
            elif kc.ndim == 2:
                kc = kc.reshape(1, kc.shape[0], kc.shape[1])
            if kc.shape[0] == 1 and batch_size > 1:
                kc = np.broadcast_to(kc, (batch_size, kc.shape[1], kc.shape[2]))
            cov_blocks.append(kc[:, :, : t_context + prediction_length])

        if past_covariates is not None:
            pc = np.ascontiguousarray(past_covariates, dtype=np.float32)
            if pc.ndim == 1:
                pc = pc.reshape(1, 1, -1)
            elif pc.ndim == 2:
                pc = pc.reshape(1, pc.shape[0], pc.shape[1])
            if pc.shape[0] == 1 and batch_size > 1:
                pc = np.broadcast_to(pc, (batch_size, pc.shape[1], pc.shape[2]))
            n_past = pc.shape[1]
            pc_full = np.empty((batch_size, n_past, t_context + prediction_length), dtype=np.float32)
            pc_full[:, :, :t_context] = pc[:, :, :t_context]
            for p_idx in range(n_past):
                pc_fut = self.forecast(
                    pc[:, p_idx, :t_context],
                    prediction_length=prediction_length,
                    past_covariates=None,
                    known_covariates=None,
                ).point
                pc_full[:, p_idx, t_context:] = pc_fut
            cov_blocks.append(pc_full)

        offset_add = None
        if cov_blocks:
            all_cov = np.concatenate(cov_blocks, axis=1)  # (B, K, T+H)
            resid_arr = np.empty_like(arr)
            cov_fut_arr = np.empty((batch_size, prediction_length), dtype=np.float32)
            for b in range(batch_size):
                x_hist = all_cov[b, :, :t_context].T
                x_fut = all_cov[b, :, t_context : t_context + prediction_length].T
                cov_h, cov_f = _fit_predict_ridge(x_hist, arr[b], x_fut, ridge_alpha=ridge_alpha)
                resid_arr[b] = arr[b] - cov_h
                cov_fut_arr[b] = cov_f
            arr = np.ascontiguousarray(resid_arr, dtype=np.float32)
            offset_add = cov_fut_arr[:, :, None]

        c_ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        f_handle = self._lib.llamojo_timesfm_forecast(
            self._handle,
            c_ptr,
            ctypes.c_int32(t_context),
            ctypes.c_int32(prediction_length),
            ctypes.c_int32(batch_size),
        )
        if not f_handle:
            raise RuntimeError("TimesFM forecast failed in llamojo C API")

        n_ch = int(self._lib.llamojo_timesfm_forecast_n_channels(f_handle))
        return TimesFMForecast(self._lib, f_handle, (batch_size, prediction_length, n_ch), offset_add=offset_add)

    def impute( self,
            context: Any,
            past_covariates: Optional[Any] = None,
            known_covariates: Optional[Any] = None,
        ) -> Any:
        """ In-place causal imputation of `NaN` gaps. Returns mutated array."""
        if np is None:
            raise ImportError("numpy is required for TimesFM imputation.")

        arr = np.ascontiguousarray(context, dtype=np.float32)
        orig_shape = arr.shape
        if arr.ndim == 1:
            arr_2d = arr.reshape(1, -1)
        else:
            arr_2d = arr

        batch_size, t_total = arr_2d.shape
        d_ptr = arr_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ret = self._lib.llamojo_timesfm_impute(
            self._handle, d_ptr, ctypes.c_int32(t_total), ctypes.c_int32(batch_size)
        )
        if ret != 0:
            raise RuntimeError("TimesFM imputation failed in llamojo C API")
        return arr.reshape(orig_shape)


lqm_registry.register("timesfm", TimesFM, aliases=("timesfm2.5", "timesfm-2.5"))

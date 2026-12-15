""" Standard time-series numerical prediction and backtesting tests for TimesFM 2.5."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_PYTHON_DIR = os.path.join(_REPO_ROOT, "python")
if _PYTHON_DIR not in sys.path:
    sys.path.insert(0, _PYTHON_DIR)

from llamojo import load_lqm


def _resolve_timesfm_model(tmp_dir: str) -> tuple[str, bool]:
    """ Return `(model_path, is_synthetic)` for TimesFM 2.5."""
    for candidate in (
        os.path.join(_REPO_ROOT, "models", "timesfm_2.5_200m_q8_0.gguf"),
        os.path.join(_REPO_ROOT, "models", "timesfm_2.5_200m.gguf"),
    ):
        if os.path.exists(candidate):
            return candidate, False

    converter_path = os.path.join(_REPO_ROOT, "tools", "convert_timesfm_to_gguf.py")
    if os.environ.get("TIMESFM_DOWNLOAD") == "1":
        target_path = os.path.join(_REPO_ROOT, "models", "timesfm_2.5_200m_q8_0.gguf")
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        dl_proc = subprocess.run(
            [
                sys.executable,
                converter_path,
                "--model-id",
                "google/timesfm-2.5-200m-pytorch",
                "--out",
                target_path,
                "--precision",
                "q8_0",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if dl_proc.returncode == 0 and os.path.exists(target_path):
            return target_path, False

    synth_path = os.path.join(tmp_dir, "synth_timesfm.gguf")
    proc = subprocess.run(
        [sys.executable, converter_path, "--synthetic", "--out", synth_path],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to generate synthetic TimesFM GGUF:\n{proc.stdout}\n{proc.stderr}"
        )
    return synth_path, True


def _save_timesfm_svg_plot(
        context: np.ndarray,
        y_true: np.ndarray,
        point: np.ndarray,
        q10: np.ndarray,
        q90: np.ndarray,
        metrics: dict[str, float],
        out_path: str,
        model_label: str,
    ) -> None:
    """ Save an SVG chart comparing historical context, real series, and TimesFM forecast."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    t_hist = len(context)
    horizon = len(y_true)
    t_ctx = np.arange(t_hist)
    t_fut = np.arange(t_hist, t_hist + horizon)

    width, height = 960, 440
    pad_l, pad_r, pad_t, pad_b = 64, 24, 52, 52
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_vals = np.concatenate([context, y_true, point, q10, q90])
    y_min = float(np.min(all_vals))
    y_max = float(np.max(all_vals))
    y_span = max(y_max - y_min, 1e-6)
    y_min -= 0.08 * y_span
    y_max += 0.08 * y_span
    y_span = y_max - y_min
    total_t = max(t_hist + horizon - 1, 1)

    def sx(t_val: float) -> float:
        """ Map time index to SVG x coordinate."""
        return pad_l + (t_val / total_t) * plot_w

    def sy(y_val: float) -> float:
        """ Map value to SVG y coordinate."""
        return pad_t + plot_h - ((y_val - y_min) / y_span) * plot_h

    def pts(xs: np.ndarray, ys: np.ndarray) -> str:
        """ Format polyline points."""
        return " ".join(f"{sx(float(x)):.2f},{sy(float(y)):.2f}" for x, y in zip(xs, ys))

    band_pts = " ".join(
        [f"{sx(float(x)):.2f},{sy(float(y)):.2f}" for x, y in zip(t_fut, q90)]
        + [f"{sx(float(x)):.2f},{sy(float(y)):.2f}" for x, y in zip(t_fut[::-1], q10[::-1])]
    )
    origin_x = sx(t_hist - 0.5)
    title = (
        f"TimesFM [{model_label}] Forecast vs Real | "
        f"MAE={metrics['mae']:.3f}, RMSE={metrics['rmse']:.3f}, MASE={metrics['mase']:.3f}"
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="{width / 2:.1f}" y="26" text-anchor="middle" font-family="sans-serif" font-size="15" font-weight="bold" fill="#0f172a">{title}</text>
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{height - pad_b}" stroke="#94a3b8" stroke-width="1.2"/>
  <line x1="{pad_l}" y1="{height - pad_b}" x2="{width - pad_r}" y2="{height - pad_b}" stroke="#94a3b8" stroke-width="1.2"/>
  <line x1="{origin_x:.2f}" y1="{pad_t}" x2="{origin_x:.2f}" y2="{height - pad_b}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4,4"/>
  <polygon points="{band_pts}" fill="#60a5fa" fill-opacity="0.25"/>
  <polyline fill="none" stroke="#475569" stroke-width="1.8" points="{pts(t_ctx, context)}"/>
  <polyline fill="none" stroke="#0f766e" stroke-width="2.2" points="{pts(t_fut, y_true)}"/>
  <polyline fill="none" stroke="#2563eb" stroke-width="2.2" stroke-dasharray="6,3" points="{pts(t_fut, point)}"/>
  <text x="{width / 2:.1f}" y="{height - 14}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#334155">Time Step (t)</text>
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


class TestTimesFMForecast(unittest.TestCase):
    """ Standard rolling-origin time-series forecasting, metric, and imputation tests for TimesFM."""

    _tmp_dir: tempfile.TemporaryDirectory[str]
    _model_path: str
    _is_synthetic: bool

    @classmethod
    def setUpClass(cls) -> None:
        """ Prepare a TimesFM GGUF checkpoint for the test suite."""
        cls._tmp_dir = tempfile.TemporaryDirectory()
        cls._model_path, cls._is_synthetic = _resolve_timesfm_model(cls._tmp_dir.name)

    @classmethod
    def tearDownClass(cls) -> None:
        """ Clean up temporary synthetic checkpoint directory."""
        cls._tmp_dir.cleanup()

    def test_rolling_origin_numerical_prediction_and_metrics(self) -> None:
        """ Evaluate TimesFM rolling-origin forecast on a trend + seasonal series."""
        t_hist = 128
        horizon = 48
        seasonality = 24
        t = np.arange(t_hist + horizon, dtype=np.float32)
        series = 20.0 + 0.15 * t + 4.0 * np.sin(2.0 * np.pi * t / seasonality)
        context, y_true = series[:t_hist], series[t_hist:]

        with load_lqm(self._model_path) as model:
            forecast = model.forecast(context, prediction_length=horizon)
            point = forecast.point.reshape(-1)
            q10 = forecast.quantile(0.1).reshape(-1)
            q90 = forecast.quantile(0.9).reshape(-1)

        self.assertEqual(point.shape, (horizon,))
        self.assertTrue(np.all(np.isfinite(point)))

        err = y_true - point
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        smape = float(np.mean(2.0 * np.abs(err) / (np.abs(y_true) + np.abs(point) + 1e-8)))
        naive_scale = float(np.mean(np.abs(context[seasonality:] - context[:-seasonality])))
        mase = mae / max(naive_scale, 1e-8)

        for metric in (mae, rmse, smape, mase):
            self.assertTrue(np.isfinite(metric))
            self.assertGreaterEqual(metric, 0.0)

        plot_path = os.path.join(_REPO_ROOT, "build", "timesfm_forecast_plot.svg")
        model_label = "Synthetic Weights (untrained)" if self._is_synthetic else "TimesFM-2.5-200M"
        if not self._is_synthetic:
            print(
                f"\nTimesFM-2.5-200M Metrics: MAE={mae:.4f}, RMSE={rmse:.4f}, "
                f"sMAPE={smape:.4f}, MASE={mase:.4f}"
            )
        _save_timesfm_svg_plot(
            context, y_true, point, q10, q90,
            {"mae": mae, "rmse": rmse, "mase": mase},
            plot_path, model_label,
        )
        self.assertTrue(os.path.isfile(plot_path))
        if not self._is_synthetic:
            print(f"Saved TimesFM [{model_label}] forecast plot to: {plot_path}")

    def test_forecast_determinism(self) -> None:
        """ Verify repeated TimesFM forecasts on identical context are deterministic."""
        context = 10.0 + 0.1 * np.arange(64, dtype=np.float32)
        with load_lqm(self._model_path) as model:
            p1 = model.forecast(context, prediction_length=16).point
            p2 = model.forecast(context, prediction_length=16).point
        np.testing.assert_array_equal(p1, p2)

    def test_causal_imputation_removes_nans(self) -> None:
        """ Verify TimesFM causal imputation fills NaN gaps while preserving observed points."""
        series = 50.0 + 0.25 * np.arange(64, dtype=np.float32)
        corrupted = series.copy()
        corrupted[20:26] = np.nan
        with load_lqm(self._model_path) as model:
            imputed = model.impute(corrupted)
        self.assertTrue(np.all(np.isfinite(imputed)))
        np.testing.assert_allclose(imputed[:20], series[:20], atol=1e-6)
        np.testing.assert_allclose(imputed[26:], series[26:], atol=1e-6)

    def test_xreg_known_covariates_shift(self) -> None:
        """ Verify XReg ridge wrapper captures exogenous known-future step shifts."""
        t_hist, horizon = 96, 24
        t = np.arange(t_hist + horizon, dtype=np.float32)
        x = np.zeros(t_hist + horizon, dtype=np.float32)
        # Historical pulses so ridge learns the +15.0 effect, plus a future pulse
        x[24:36] = 1.0
        x[60:72] = 1.0
        x[t_hist:] = 1.0
        series = 20.0 + 0.05 * t + 15.0 * x
        context, y_true = series[:t_hist], series[t_hist:]

        with load_lqm(self._model_path) as model:
            fc_uni = model.forecast(context, prediction_length=horizon).point.reshape(-1)
            fc_cov_obj = model.forecast(context, prediction_length=horizon, known_covariates=x)
            fc_cov = fc_cov_obj.point.reshape(-1)
            fc_q50 = fc_cov_obj.quantile(0.5).reshape(-1)

        mae_uni = float(np.mean(np.abs(y_true - fc_uni)))
        mae_cov = float(np.mean(np.abs(y_true - fc_cov)))
        self.assertLess(mae_cov, mae_uni)
        self.assertTrue(np.all(np.isfinite(fc_q50)))


if __name__ == "__main__":
    unittest.main()

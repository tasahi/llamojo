""" Standard time-series numerical prediction and backtesting tests for Timestral."""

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


def _resolve_timestral_model(tmp_dir: str) -> tuple[str, bool]:
    """ Return `(model_path, is_synthetic)`, downloading `mistralai/Timestral-28M` if missing."""
    target_path = os.path.join(_REPO_ROOT, "models", "timestral_28m.gguf")
    for candidate in (target_path, "/tmp/timestral_28m.gguf"):
        if os.path.exists(candidate):
            return candidate, False

    converter_path = os.path.join(_REPO_ROOT, "tools", "convert_timestral_to_gguf.py")
    if os.environ.get("TIMESTRAL_NO_DOWNLOAD") != "1":
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        print(f"\nDownloading and converting mistralai/Timestral-28M -> {target_path}...")
        dl_proc = subprocess.run(
            [
                sys.executable,
                converter_path,
                "--model-id",
                "mistralai/Timestral-28M",
                "--out",
                target_path,
                "--precision",
                "f32",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if dl_proc.returncode == 0 and os.path.exists(target_path):
            return target_path, False
        print(
            f"Warning: could not download mistralai/Timestral-28M "
            f"(exit={dl_proc.returncode}); falling back to synthetic weights.\n"
            f"{dl_proc.stderr.strip()}"
        )

    synth_path = os.path.join(tmp_dir, "synth_timestral.gguf")
    proc = subprocess.run(
        [
            sys.executable,
            converter_path,
            "--synthetic",
            "--out",
            synth_path,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to generate synthetic Timestral GGUF:\n{proc.stdout}\n{proc.stderr}"
        )
    return synth_path, True


def _save_forecast_plot(
        context: np.ndarray,
        y_true: np.ndarray,
        median: np.ndarray,
        q10: np.ndarray,
        q90: np.ndarray,
        metrics: dict[str, float],
        out_path: str,
        model_label: str = "Timestral",
    ) -> None:
    """ Save a plot comparing historical context, real holdout values, and Timestral forecast."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    t_hist = len(context)
    horizon = len(y_true)
    t_ctx = np.arange(t_hist)
    t_fut = np.arange(t_hist, t_hist + horizon)

    if not out_path.lower().endswith(".svg"):
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(10, 4.5), dpi=140)
            ax.plot(t_ctx, context, color="#475569", linewidth=1.6, label="Historical Context")
            ax.plot(t_fut, y_true, color="#0f766e", linewidth=2.0, label="Real Series (Ground Truth)")
            ax.plot(t_fut, median, color="#2563eb", linewidth=2.0, linestyle="--", label="Timestral Forecast (q=0.50)")
            ax.fill_between(t_fut, q10, q90, color="#60a5fa", alpha=0.25, label="80% Interval (q=0.10..0.90)")
            ax.axvline(t_hist - 0.5, color="#94a3b8", linestyle=":", linewidth=1.2, label="Forecast Origin")
            ax.set_title(
                f"Timestral [{model_label}] Forecast vs Real | "
                f"MAE={metrics['mae']:.3f}, RMSE={metrics['rmse']:.3f}, "
                f"MASE={metrics['mase']:.3f}, PICP80={metrics['picp_80']:.2f}"
            )
            ax.set_xlabel("Time Step (t)")
            ax.set_ylabel("Value")
            ax.grid(True, alpha=0.25)
            ax.legend(loc="best", fontsize=8)
            fig.tight_layout()
            fig.savefig(out_path)
            plt.close(fig)
            return
        except ImportError:
            pass

    # Zero-dependency SVG fallback
    width, height = 960, 440
    pad_l, pad_r, pad_t, pad_b = 64, 24, 52, 52
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_vals = np.concatenate([context, y_true, median, q10, q90])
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
        """ Map series value to SVG y coordinate."""
        return pad_t + plot_h - ((y_val - y_min) / y_span) * plot_h

    def pts(xs: np.ndarray, ys: np.ndarray) -> str:
        """ Format coordinate pairs for an SVG polyline."""
        return " ".join(f"{sx(float(x)):.2f},{sy(float(y)):.2f}" for x, y in zip(xs, ys))

    band_pts = " ".join(
        [f"{sx(float(x)):.2f},{sy(float(y)):.2f}" for x, y in zip(t_fut, q90)]
        + [f"{sx(float(x)):.2f},{sy(float(y)):.2f}" for x, y in zip(t_fut[::-1], q10[::-1])]
    )

    grid_lines = []
    for i in range(5):
        frac = i / 4.0
        yv = y_min + frac * y_span
        yp = sy(yv)
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{yp:.2f}" x2="{width - pad_r}" y2="{yp:.2f}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{pad_l - 8}" y="{yp + 4:.2f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="11" fill="#64748b">{yv:.1f}</text>'
        )

    origin_x = sx(t_hist - 0.5)
    title = (
        f"Timestral [{model_label}] Forecast vs Real | "
        f"MAE={metrics['mae']:.3f}, RMSE={metrics['rmse']:.3f}, "
        f"MASE={metrics['mase']:.3f}, PICP80={metrics['picp_80']:.2f}"
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="{width / 2:.1f}" y="26" text-anchor="middle" font-family="sans-serif" font-size="15" font-weight="bold" fill="#0f172a">{title}</text>
  {"".join(grid_lines)}
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{height - pad_b}" stroke="#94a3b8" stroke-width="1.2"/>
  <line x1="{pad_l}" y1="{height - pad_b}" x2="{width - pad_r}" y2="{height - pad_b}" stroke="#94a3b8" stroke-width="1.2"/>
  <line x1="{origin_x:.2f}" y1="{pad_t}" x2="{origin_x:.2f}" y2="{height - pad_b}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4,4"/>
  <polygon points="{band_pts}" fill="#60a5fa" fill-opacity="0.25"/>
  <polyline fill="none" stroke="#475569" stroke-width="1.8" points="{pts(t_ctx, context)}"/>
  <polyline fill="none" stroke="#0f766e" stroke-width="2.2" points="{pts(t_fut, y_true)}"/>
  <polyline fill="none" stroke="#2563eb" stroke-width="2.2" stroke-dasharray="6,3" points="{pts(t_fut, median)}"/>
  <text x="{width / 2:.1f}" y="{height - 14}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#334155">Time Step (t)</text>
  <g font-family="sans-serif" font-size="11" fill="#1e293b">
    <line x1="{pad_l + 12}" y1="{pad_t + 14}" x2="{pad_l + 32}" y2="{pad_t + 14}" stroke="#475569" stroke-width="2"/>
    <text x="{pad_l + 38}" y="{pad_t + 18}">Historical Context</text>
    <line x1="{pad_l + 160}" y1="{pad_t + 14}" x2="{pad_l + 180}" y2="{pad_t + 14}" stroke="#0f766e" stroke-width="2.2"/>
    <text x="{pad_l + 186}" y="{pad_t + 18}">Real Series</text>
    <line x1="{pad_l + 275}" y1="{pad_t + 14}" x2="{pad_l + 295}" y2="{pad_t + 14}" stroke="#2563eb" stroke-width="2.2" stroke-dasharray="6,3"/>
    <text x="{pad_l + 301}" y="{pad_t + 18}">Timestral Forecast (q=0.50)</text>
    <rect x="{pad_l + 470}" y="{pad_t + 8}" width="16" height="10" fill="#60a5fa" fill-opacity="0.35"/>
    <text x="{pad_l + 492}" y="{pad_t + 18}">80% Interval (q=0.10..0.90)</text>
  </g>
</svg>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)


class TestTimestralForecast(unittest.TestCase):
    """ Standard rolling-origin time-series forecasting, metric, and imputation tests."""

    _tmp_dir: tempfile.TemporaryDirectory[str]
    _model_path: str
    _is_synthetic: bool

    @classmethod
    def setUpClass(cls) -> None:
        """ Prepare a Timestral GGUF checkpoint for the test suite."""
        cls._tmp_dir = tempfile.TemporaryDirectory()
        cls._model_path, cls._is_synthetic = _resolve_timestral_model(cls._tmp_dir.name)

    @classmethod
    def tearDownClass(cls) -> None:
        """ Clean up temporary synthetic checkpoint directory."""
        cls._tmp_dir.cleanup()

    def test_rolling_origin_numerical_prediction_and_metrics(self) -> None:
        """ Evaluate rolling-origin forecast on a trend + seasonal series with standard metrics."""
        t_hist = 288
        horizon = 48
        seasonality = 24
        t = np.arange(t_hist + horizon, dtype=np.float32)
        series = 20.0 + 0.15 * t + 4.0 * np.sin(2.0 * np.pi * t / seasonality)

        context = series[:t_hist]
        y_true = series[t_hist:]
        known_covariates = np.stack(
            [
                np.sin(2.0 * np.pi * t / seasonality),
                np.cos(2.0 * np.pi * t / seasonality),
                t / float(t_hist + horizon),
            ],
            axis=0,
        ).astype(np.float32)[None, :, :]

        with load_lqm(self._model_path) as model:
            forecast = model.forecast(
                context,
                prediction_length=horizon,
                known_covariates=known_covariates,
            )
            q = forecast.quantiles.copy()
            median = forecast.median.copy().reshape(-1)
            q10 = forecast.quantile(0.10).reshape(-1)
            q90 = forecast.quantile(0.90).reshape(-1)

        self.assertEqual(q.shape, (1, 1, horizon, 21))
        self.assertTrue(np.all(np.isfinite(q)))
        # Non-crossing quantile monotonicity across the 21 quantile knots
        self.assertTrue(np.all(np.diff(q, axis=-1) >= -1e-5))

        # Standard point-forecast error metrics
        err = y_true - median
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        smape = float(
            np.mean(2.0 * np.abs(err) / (np.abs(y_true) + np.abs(median) + 1e-8))
        )
        naive_scale = float(np.mean(np.abs(context[seasonality:] - context[:-seasonality])))
        mase = mae / max(naive_scale, 1e-8)

        # Standard probabilistic metrics: mean Pinball Loss (WQL proxy) and 80% PICP
        taus = np.linspace(0.05, 0.95, 21, dtype=np.float32)
        q_pred = q[0, 0]  # (horizon, 21)
        diff = y_true[:, None] - q_pred
        pinball = np.maximum(taus[None, :] * diff, (taus[None, :] - 1.0) * diff)
        mean_pinball = float(np.mean(pinball))
        picp_80 = float(np.mean((y_true >= q10) & (y_true <= q90)))

        for metric in (mae, rmse, smape, mase, mean_pinball, picp_80):
            self.assertTrue(np.isfinite(metric))
            self.assertGreaterEqual(metric, 0.0)

        if not self._is_synthetic:
            print(
                f"\nTimestral-28M Metrics: MAE={mae:.4f}, RMSE={rmse:.4f}, "
                f"sMAPE={smape:.4f}, MASE={mase:.4f}, PICP80={picp_80:.2f}"
            )
            self.assertLess(mase, 1.5)
            self.assertGreaterEqual(picp_80, 0.25)

        plot_path = os.environ.get(
            "TIMESTRAL_PLOT_PATH",
            os.path.join(_REPO_ROOT, "build", "timestral_forecast_plot.svg"),
        )
        model_label = "Synthetic Weights (untrained)" if self._is_synthetic else "Timestral-28M"
        _save_forecast_plot(
            context=context,
            y_true=y_true,
            median=median,
            q10=q10,
            q90=q90,
            metrics={
                "mae": mae,
                "rmse": rmse,
                "mase": mase,
                "picp_80": picp_80,
            },
            out_path=plot_path,
            model_label=model_label,
        )
        self.assertTrue(os.path.isfile(plot_path))
        self.assertGreater(os.path.getsize(plot_path), 0)
        print(f"\nSaved Timestral [{model_label}] forecast plot to: {plot_path}")

    def test_forecast_determinism(self) -> None:
        """ Verify repeated forecasts on identical context produce identical medians."""
        t = np.arange(64, dtype=np.float32)
        context = 10.0 + 0.1 * t

        with load_lqm(self._model_path) as model:
            f1 = model.forecast(context, prediction_length=16).median.copy()
            f2 = model.forecast(context, prediction_length=16).median.copy()

        np.testing.assert_array_equal(f1, f2)

    def test_causal_imputation_removes_nans(self) -> None:
        """ Verify causal imputation fills contiguous NaN gaps while preserving observed values."""
        t = np.arange(64, dtype=np.float32)
        series = 50.0 + 0.25 * t
        corrupted = series.copy()
        corrupted[20:26] = np.nan

        with load_lqm(self._model_path) as model:
            imputed = model.impute(corrupted)

        self.assertEqual(imputed.shape, series.shape)
        self.assertTrue(np.all(np.isfinite(imputed)))
        np.testing.assert_allclose(imputed[:20], series[:20], atol=1e-6)
        np.testing.assert_allclose(imputed[26:], series[26:], atol=1e-6)


if __name__ == "__main__":
    unittest.main()

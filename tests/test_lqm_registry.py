""" Unit tests for the pluggable LQM base interface and registry (`python/llamojo/lqm.py`)."""

from __future__ import annotations

import os
import sys
import unittest
from typing import Any, Optional

_PYTHON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python"))
if _PYTHON_DIR not in sys.path:
    sys.path.insert(0, _PYTHON_DIR)

from llamojo import (
    BaseQuantitativeForecaster,
    LQMRegistry,
    TimesFM,
    Timestral,
    load_lqm,
    lqm_registry,
)


class _DummyLQM(BaseQuantitativeForecaster):
    """ Minimal dummy LQM forecaster for registry unit tests."""

    def __init__(self, model_path: str, **kwargs: Any) -> None:
        """ Initialize dummy forecaster with `model_path` and extra kwargs."""
        self.model_path = model_path
        self.kwargs = kwargs
        self.closed = False

    def forecast( self,
            context: Any,
            prediction_length: int = 32,
            past_covariates: Optional[Any] = None,
            known_covariates: Optional[Any] = None,
        ) -> Any:
        """ Return a dummy forecast payload."""
        return {"model_path": self.model_path, "horizon": prediction_length}

    def impute( self,
            context: Any,
            past_covariates: Optional[Any] = None,
            known_covariates: Optional[Any] = None,
        ) -> Any:
        """ Return `context` unchanged."""
        return context

    def close(self) -> None:
        """ Mark dummy forecaster as closed."""
        self.closed = True


class TestLQMRegistry(unittest.TestCase):
    """ Verify pluggable LQM registration, lookup, and dispatch."""

    def test_timestral_preregistered(self) -> None:
        """ Verify `timestral` and `timesfm` are pre-registered and subclass `BaseQuantitativeForecaster`."""
        self.assertTrue(issubclass(Timestral, BaseQuantitativeForecaster))
        self.assertIn("timestral", lqm_registry.list_architectures())
        self.assertIs(lqm_registry.get("timestral"), Timestral)

        self.assertTrue(issubclass(TimesFM, BaseQuantitativeForecaster))
        self.assertIn("timesfm", lqm_registry.list_architectures())
        self.assertIs(lqm_registry.get("timesfm"), TimesFM)
        self.assertIs(lqm_registry.get("timesfm-2.5"), TimesFM)

    def test_custom_lqm_registration_and_dispatch(self) -> None:
        """ Verify custom LQM registration, alias resolution, and unknown-arch errors."""
        reg = LQMRegistry()
        reg.register("dummy_lqm", _DummyLQM, aliases=("dummy", "custom-ts"))
        self.assertEqual(reg.list_architectures(), ["dummy_lqm"])
        self.assertIs(reg.get("dummy"), _DummyLQM)
        self.assertIs(reg.get("CUSTOM-TS"), _DummyLQM)

        with reg.load("fake_model.gguf", arch="dummy", n_threads=2) as model:
            self.assertIsInstance(model, _DummyLQM)
            res = model.forecast([1.0, 2.0], prediction_length=8)
            self.assertEqual(res["horizon"], 8)
            self.assertEqual(model.kwargs["n_threads"], 2)
        self.assertTrue(model.closed)

        with self.assertRaises(KeyError):
            reg.get("nonexistent_arch")

        self.assertTrue(callable(load_lqm))


if __name__ == "__main__":
    unittest.main()

""" Pluggable Large Quantitative Model (LQM) base interface and registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence


class BaseQuantitativeForecaster(ABC):
    """ Abstract base class for Large Quantitative Model (LQM) forecasters."""

    @abstractmethod
    def forecast( self,
            context: Any,
            prediction_length: int = 32,
            past_covariates: Optional[Any] = None,
            known_covariates: Optional[Any] = None,
        ) -> Any:
        """ Generate a probabilistic or point forecast from historical context."""

    @abstractmethod
    def impute( self,
            context: Any,
            past_covariates: Optional[Any] = None,
            known_covariates: Optional[Any] = None,
        ) -> Any:
        """ Perform causal missing-data imputation on `context`."""

    @abstractmethod
    def close(self) -> None:
        """ Release underlying native model resources."""

    def __enter__(self) -> BaseQuantitativeForecaster:
        """ Enter context manager."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """ Exit context manager and close underlying resources."""
        self.close()


class LQMRegistry:
    """ Registry mapping LQM architecture names and aliases to forecaster classes."""

    def __init__(self) -> None:
        """ Initialize an empty LQM architecture registry."""
        self._registry: Dict[str, type[BaseQuantitativeForecaster]] = {}
        self._aliases: Dict[str, str] = {}

    def register( self,
            name: str,
            cls: type[BaseQuantitativeForecaster],
            *,
            aliases: Sequence[str] = (),
        ) -> None:
        """ Register a forecaster class under `name` and optional `aliases`."""
        key = name.strip().lower()
        self._registry[key] = cls
        for alias in aliases:
            self._aliases[alias.strip().lower()] = key

    def get(self, name: str) -> type[BaseQuantitativeForecaster]:
        """ Look up a registered forecaster class by architecture `name` or alias."""
        key = name.strip().lower()
        canonical = self._aliases.get(key, key)
        if canonical not in self._registry:
            raise KeyError(
                f"Unknown LQM architecture '{name}'. Registered: {self.list_architectures()}"
            )
        return self._registry[canonical]

    def list_architectures(self) -> List[str]:
        """ Return sorted canonical names of registered LQM architectures."""
        return sorted(self._registry.keys())

    def detect_architecture(self, model_path: str) -> str:
        """ Detect the LQM architecture from GGUF metadata, defaulting to `'timestral'`."""
        try:
            from gguf import GGUFReader  # type: ignore

            reader = GGUFReader(model_path, "r")
            field = reader.get_field("general.architecture")
            if field is not None and field.parts:
                raw = field.parts[-1]
                arch = bytes(raw).decode("utf-8", errors="ignore").strip("\x00").strip().lower()
                if arch:
                    return arch
        except Exception:
            pass
        return "timestral"

    def load( self,
            model_path: str,
            arch: Optional[str] = None,
            **kwargs: Any,
        ) -> BaseQuantitativeForecaster:
        """ Instantiate a registered LQM forecaster for `model_path`."""
        resolved_arch = arch if arch is not None else self.detect_architecture(model_path)
        cls = self.get(resolved_arch)
        return cls(model_path=model_path, **kwargs)


lqm_registry = LQMRegistry()


def load_lqm(
        model_path: str,
        arch: Optional[str] = None,
        **kwargs: Any,
    ) -> BaseQuantitativeForecaster:
    """ Convenience helper to load an LQM model via the global `lqm_registry`."""
    return lqm_registry.load(model_path, arch=arch, **kwargs)

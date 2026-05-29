"""Abstract base class and result dataclass for all ChronoForge forecasters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import polars as pl


@dataclass
class ForecastResult:
    """Unified forecast output, returned by every BaseForecaster.

    Attributes
    ----------
    point:
        DataFrame with columns ``timestamp`` and ``y_hat`` (point forecast).
    quantiles:
        DataFrame with columns ``timestamp``, ``q_0.05``, ``q_0.50``, ``q_0.95``,
        or ``None`` if the model does not support quantile forecasts.
    model_name:
        Human-readable model identifier.
    elapsed_sec:
        Wall-clock time taken for the predict call.
    metadata:
        Arbitrary key-value pairs (e.g. best HPO params, CV MASE).
    """

    point: pl.DataFrame
    quantiles: pl.DataFrame | None
    model_name: str
    elapsed_sec: float
    metadata: dict = field(default_factory=dict)


class BaseForecaster(ABC):
    """Contract that every forecaster in ChronoForge must satisfy.

    Convention
    ----------
    * ``train`` DataFrames always have ``timestamp`` (UTC Datetime) and
      ``y`` (float) columns, plus optional exogenous columns.
    * ``fit`` must be called before ``predict``.
    * ``predict`` returns a :class:`ForecastResult` with timestamps aligned
      to the forecast horizon.
    """

    # ------------------------------------------------------------------
    # Abstract methods
    # ------------------------------------------------------------------

    @abstractmethod
    def fit(self, train: pl.DataFrame, **kwargs) -> None:
        """Fit the model on a training DataFrame.

        Parameters
        ----------
        train:
            DataFrame with at minimum ``timestamp`` and ``y`` columns.
        **kwargs:
            Model-specific fit options.
        """

    @abstractmethod
    def predict(
        self,
        horizon: int,
        exog_future: pl.DataFrame | None = None,
    ) -> ForecastResult:
        """Generate forecasts for the next ``horizon`` steps.

        Parameters
        ----------
        horizon:
            Number of time steps to forecast.
        exog_future:
            Optional exogenous features for the forecast horizon.

        Returns
        -------
        ForecastResult
        """

    # ------------------------------------------------------------------
    # Abstract properties
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def supports_exogenous(self) -> bool:
        """Whether this model can accept exogenous regressors at predict time."""

    @property
    @abstractmethod
    def supports_quantiles(self) -> bool:
        """Whether this model returns calibrated quantile forecasts."""

    # ------------------------------------------------------------------
    # Helpers (shared, non-abstract)
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        """Default name derived from class name; override in subclasses."""
        return self.__class__.__name__

"""Naive and SeasonalNaive baseline forecasters.

These must always be run — MASE is undefined without a seasonal naive baseline,
and complex models that fail to beat SeasonalNaive_24 are worth investigating.
"""

from __future__ import annotations

import time
from datetime import timedelta

import polars as pl

from chronoforge.models.base import BaseForecaster, ForecastResult


class NaiveForecaster(BaseForecaster):
    """Forecast y_hat[t+h] = y[t] (repeat last observed value)."""

    def __init__(self) -> None:
        self._last_value: float | None = None
        self._last_ts: pl.Series | None = None

    # ------------------------------------------------------------------

    def fit(self, train: pl.DataFrame, **kwargs) -> None:
        self._last_value = train["y"].tail(1).item()
        self._last_ts = train["timestamp"].tail(1)

    def predict(
        self,
        horizon: int,
        exog_future: pl.DataFrame | None = None,
    ) -> ForecastResult:
        if self._last_value is None or self._last_ts is None:
            raise RuntimeError("Call fit() before predict().")
        t0 = time.perf_counter()
        base_ts = self._last_ts.item()
        timestamps = [base_ts + timedelta(hours=h) for h in range(1, horizon + 1)]
        point = pl.DataFrame({
            "timestamp": timestamps,
            "y_hat": [self._last_value] * horizon,
        })
        return ForecastResult(
            point=point,
            quantiles=None,
            model_name="Naive",
            elapsed_sec=time.perf_counter() - t0,
        )

    @property
    def supports_exogenous(self) -> bool:
        return False

    @property
    def supports_quantiles(self) -> bool:
        return False


class SeasonalNaiveForecaster(BaseForecaster):
    """Forecast y_hat[t+h] = y[t + h - period] (last season repeat).

    Parameters
    ----------
    period:
        Seasonality period in rows (hours for hourly data).
        Typical values: 24 (daily), 168 (weekly).
    """

    def __init__(self, period: int = 24) -> None:
        if period < 1:
            raise ValueError(f"period must be >= 1, got {period}")
        self.period = period
        self._history: pl.DataFrame | None = None

    # ------------------------------------------------------------------

    def fit(self, train: pl.DataFrame, **kwargs) -> None:
        # Keep the last `period` rows — all we need for prediction
        self._history = train.tail(self.period).select(["timestamp", "y"])

    def predict(
        self,
        horizon: int,
        exog_future: pl.DataFrame | None = None,
    ) -> ForecastResult:
        if self._history is None:
            raise RuntimeError("Call fit() before predict().")
        t0 = time.perf_counter()

        hist_y = self._history["y"].to_list()
        hist_ts = self._history["timestamp"].to_list()
        last_ts = hist_ts[-1]

        timestamps: list = []
        y_hats: list[float] = []
        for h in range(1, horizon + 1):
            idx = (h - 1) % self.period
            timestamps.append(last_ts + timedelta(hours=h))
            y_hats.append(float(hist_y[idx]))

        point = pl.DataFrame({"timestamp": timestamps, "y_hat": y_hats})
        return ForecastResult(
            point=point,
            quantiles=None,
            model_name=f"SeasonalNaive_{self.period}",
            elapsed_sec=time.perf_counter() - t0,
        )

    @property
    def supports_exogenous(self) -> bool:
        return False

    @property
    def supports_quantiles(self) -> bool:
        return False

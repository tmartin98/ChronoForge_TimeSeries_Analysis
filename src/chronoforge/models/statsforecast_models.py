"""AutoARIMA and AutoETS wrappers around statsforecast.

Both wrappers convert ChronoForge Polars DataFrames to the long-format
pandas DataFrame expected by statsforecast, then convert results back
to Polars.

Notes
-----
* ``unique_id`` is set to ``"series_0"`` — single-series use case.
* AutoARIMA with ``season_length=168`` (weekly) can be very slow on
  hourly data. Use ``season_length=24`` (daily) unless you have patience.
* AutoETS uses an identity transform — log transform is unsafe when
  prices can be negative (energy markets allow negative prices).
"""

from __future__ import annotations

import logging
import time
from datetime import timedelta

import polars as pl

from chronoforge.models.base import BaseForecaster, ForecastResult

log = logging.getLogger(__name__)

_UNIQUE_ID = "series_0"


def _to_statsforecast_df(train: pl.DataFrame) -> "pd.DataFrame":  # type: ignore[name-defined]
    """Convert a Polars train DataFrame to the statsforecast long format."""
    import pandas as pd  # noqa: PLC0415

    pdf = train.select(["timestamp", "y"]).to_pandas()
    pdf = pdf.rename(columns={"timestamp": "ds", "y": "y"})
    pdf["unique_id"] = _UNIQUE_ID
    pdf["ds"] = pd.to_datetime(pdf["ds"], utc=True)
    return pdf[["unique_id", "ds", "y"]]


def _parse_forecast(sf_pred, horizon: int, last_ts) -> pl.DataFrame:
    """Extract point forecast from statsforecast output into Polars."""
    col = [c for c in sf_pred.columns if c not in ("unique_id", "ds")]
    if not col:
        raise ValueError(f"Unexpected statsforecast output columns: {sf_pred.columns.tolist()}")
    y_hat_col = col[0]
    timestamps = [last_ts + timedelta(hours=h) for h in range(1, horizon + 1)]
    y_hats = sf_pred[y_hat_col].tolist()
    return pl.DataFrame({"timestamp": timestamps, "y_hat": y_hats})


# ---------------------------------------------------------------------------
# AutoARIMA
# ---------------------------------------------------------------------------


class AutoARIMAForecaster(BaseForecaster):
    """Wrapper around :class:`statsforecast.models.AutoARIMA`.

    Parameters
    ----------
    season_length:
        Seasonal period (24 = daily, 168 = weekly). Prefer 24 for speed.
    n_jobs:
        Number of parallel jobs passed to StatsForecast.
    """

    def __init__(self, season_length: int = 24, n_jobs: int = -1) -> None:
        self.season_length = season_length
        self.n_jobs = n_jobs
        self._sf = None
        self._last_ts = None

    def fit(self, train: pl.DataFrame, **kwargs) -> None:
        from statsforecast import StatsForecast  # noqa: PLC0415
        from statsforecast.models import AutoARIMA  # noqa: PLC0415

        train_pd = _to_statsforecast_df(train)
        self._last_ts = train["timestamp"].max()

        self._sf = StatsForecast(
            models=[AutoARIMA(season_length=self.season_length)],
            freq="h",
            n_jobs=self.n_jobs,
            verbose=False,
        )
        log.info("Fitting AutoARIMA (season_length=%d)…", self.season_length)
        self._sf.fit(df=train_pd)

    def predict(
        self,
        horizon: int,
        exog_future: pl.DataFrame | None = None,
    ) -> ForecastResult:
        if self._sf is None or self._last_ts is None:
            raise RuntimeError("Call fit() before predict().")
        t0 = time.perf_counter()
        try:
            pred = self._sf.predict(h=horizon)
        except Exception as exc:  # noqa: BLE001
            log.warning("AutoARIMA predict failed (%s); falling back to Naive.", exc)
            from chronoforge.models.naive import NaiveForecaster  # noqa: PLC0415
            fallback = NaiveForecaster()
            # Reconstruct train from fitted history — statsforecast keeps it
            history_y = self._sf.forecast_fitted_values()["AutoARIMA"].tolist()
            timestamps_raw = self._sf.forecast_fitted_values()["ds"].tolist()
            dummy_train = pl.DataFrame({
                "timestamp": timestamps_raw,
                "y": history_y,
            })
            fallback.fit(dummy_train)
            return fallback.predict(horizon)

        point = _parse_forecast(pred, horizon, self._last_ts)
        return ForecastResult(
            point=point,
            quantiles=None,
            model_name=f"AutoARIMA_s{self.season_length}",
            elapsed_sec=time.perf_counter() - t0,
        )

    @property
    def supports_exogenous(self) -> bool:
        return False  # exog support requires statsforecast >= 1.7 & proper setup

    @property
    def supports_quantiles(self) -> bool:
        return False


# ---------------------------------------------------------------------------
# AutoETS
# ---------------------------------------------------------------------------


class AutoETSForecaster(BaseForecaster):
    """Wrapper around :class:`statsforecast.models.AutoETS`.

    Uses an identity transform (no log) because energy prices can be negative.

    Parameters
    ----------
    season_length:
        Seasonal period (24 = daily).
    """

    def __init__(self, season_length: int = 24, n_jobs: int = -1) -> None:
        self.season_length = season_length
        self.n_jobs = n_jobs
        self._sf = None
        self._last_ts = None

    def fit(self, train: pl.DataFrame, **kwargs) -> None:
        from statsforecast import StatsForecast  # noqa: PLC0415
        from statsforecast.models import AutoETS  # noqa: PLC0415

        train_pd = _to_statsforecast_df(train)
        self._last_ts = train["timestamp"].max()

        self._sf = StatsForecast(
            models=[AutoETS(season_length=self.season_length)],
            freq="h",
            n_jobs=self.n_jobs,
            verbose=False,
        )
        log.info("Fitting AutoETS (season_length=%d)…", self.season_length)
        self._sf.fit(df=train_pd)

    def predict(
        self,
        horizon: int,
        exog_future: pl.DataFrame | None = None,
    ) -> ForecastResult:
        if self._sf is None or self._last_ts is None:
            raise RuntimeError("Call fit() before predict().")
        t0 = time.perf_counter()
        pred = self._sf.predict(h=horizon)
        point = _parse_forecast(pred, horizon, self._last_ts)
        return ForecastResult(
            point=point,
            quantiles=None,
            model_name=f"AutoETS_s{self.season_length}",
            elapsed_sec=time.perf_counter() - t0,
        )

    @property
    def supports_exogenous(self) -> bool:
        return False

    @property
    def supports_quantiles(self) -> bool:
        return False

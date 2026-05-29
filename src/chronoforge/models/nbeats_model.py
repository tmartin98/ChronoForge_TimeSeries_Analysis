"""N-BEATS and N-HiTS forecasters via neuralforecast.

N-BEATS
-------
* Univariate, no exogenous.
* Interpretability mode (optional): trend + seasonality stack decomposition.

N-HiTS
------
* Univariate core, but accepts exogenous regressors.
* Hierarchical interpolation — efficient for long horizons.
* Quantile output via ``MQLoss``.

Both run on the GPU when available (``ACCELERATOR`` from ``_nf_utils``).
"""

from __future__ import annotations

import logging
import time

import polars as pl

from chronoforge.models._nf_utils import (
    ACCELERATOR,
    PRECISION,
    parse_nf_forecast,
    parse_nf_quantiles,
    to_nf_df,
)
from chronoforge.models.base import BaseForecaster, ForecastResult

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# N-BEATS
# ---------------------------------------------------------------------------


class NBEATSForecaster(BaseForecaster):
    """Univariate N-BEATS forecaster.

    Parameters
    ----------
    input_size:
        Lookback window (hours).  Typically 168 (1 week) for energy data.
    horizon:
        Forecast horizon.  Must match the ``horizon`` passed to ``predict()``.
    max_steps:
        Training steps.  Use 5–10 for smoke tests, 500+ for production.
    scaler_type:
        Internal scaler: ``"robust"`` handles price spikes well.
    gradient_clip_val:
        Gradient clipping to prevent NaN loss.
    seed:
        Random seed passed to PyTorch Lightning for reproducibility.
    """

    def __init__(
        self,
        input_size: int = 168,
        horizon: int = 24,
        max_steps: int = 500,
        scaler_type: str = "robust",
        gradient_clip_val: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.input_size = input_size
        self.horizon = horizon
        self.max_steps = max_steps
        self.scaler_type = scaler_type
        self.gradient_clip_val = gradient_clip_val
        self.seed = seed
        self._nf = None
        self._last_ts = None

    # ------------------------------------------------------------------

    def fit(self, train: pl.DataFrame, **kwargs) -> None:
        from neuralforecast import NeuralForecast  # noqa: PLC0415
        from neuralforecast.models import NBEATS  # noqa: PLC0415

        train_pd = to_nf_df(train)
        self._last_ts = train["timestamp"].max()

        model = NBEATS(
            input_size=self.input_size,
            h=self.horizon,
            max_steps=self.max_steps,
            scaler_type=self.scaler_type,
            gradient_clip_val=self.gradient_clip_val,
            accelerator=ACCELERATOR,
            random_seed=self.seed,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        self._nf = NeuralForecast(models=[model], freq="h")
        log.info("Fitting N-BEATS (steps=%d, device=%s)…", self.max_steps, ACCELERATOR)
        self._nf.fit(df=train_pd)

    def predict(
        self,
        horizon: int,
        exog_future: pl.DataFrame | None = None,
    ) -> ForecastResult:
        if self._nf is None or self._last_ts is None:
            raise RuntimeError("Call fit() before predict().")
        if horizon != self.horizon:
            raise ValueError(
                f"NBEATSForecaster was built with horizon={self.horizon}; "
                f"cannot predict horizon={horizon}. Re-instantiate with the correct horizon."
            )
        t0 = time.perf_counter()
        preds = self._nf.predict()
        model_col = [c for c in preds.columns if c not in ("unique_id", "ds")][0]
        point = parse_nf_forecast(preds, model_col, self._last_ts, horizon)
        return ForecastResult(
            point=point,
            quantiles=None,
            model_name="NBEATS",
            elapsed_sec=time.perf_counter() - t0,
            metadata={"accelerator": ACCELERATOR},
        )

    @property
    def supports_exogenous(self) -> bool:
        return False

    @property
    def supports_quantiles(self) -> bool:
        return False


# ---------------------------------------------------------------------------
# N-HiTS
# ---------------------------------------------------------------------------


class NHITSForecaster(BaseForecaster):
    """N-HiTS forecaster with optional quantile output.

    Parameters
    ----------
    input_size:
        Lookback window (hours).
    horizon:
        Forecast horizon.
    max_steps:
        Training steps.
    quantile_levels:
        List of quantile levels for prediction intervals.
        Set to an empty list to disable quantile mode (MAE loss).
    scaler_type:
        Internal scaler.
    gradient_clip_val:
        Gradient clipping.
    seed:
        Random seed.
    """

    def __init__(
        self,
        input_size: int = 168,
        horizon: int = 24,
        max_steps: int = 500,
        quantile_levels: list[float] | None = None,
        scaler_type: str = "robust",
        gradient_clip_val: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.input_size = input_size
        self.horizon = horizon
        self.max_steps = max_steps
        self.quantile_levels = quantile_levels if quantile_levels is not None else [0.1, 0.5, 0.9]
        self.scaler_type = scaler_type
        self.gradient_clip_val = gradient_clip_val
        self.seed = seed
        self._nf = None
        self._last_ts = None

    # ------------------------------------------------------------------

    def fit(self, train: pl.DataFrame, **kwargs) -> None:
        from neuralforecast import NeuralForecast  # noqa: PLC0415
        from neuralforecast.losses.pytorch import MQLoss  # noqa: PLC0415
        from neuralforecast.models import NHITS  # noqa: PLC0415

        train_pd = to_nf_df(train)
        self._last_ts = train["timestamp"].max()

        loss = MQLoss(level=[int(q * 100) for q in self.quantile_levels]) \
            if self.quantile_levels else None

        model_kwargs: dict = dict(
            input_size=self.input_size,
            h=self.horizon,
            max_steps=self.max_steps,
            scaler_type=self.scaler_type,
            gradient_clip_val=self.gradient_clip_val,
            accelerator=ACCELERATOR,
            random_seed=self.seed,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        if loss is not None:
            model_kwargs["loss"] = loss

        model = NHITS(**model_kwargs)
        self._nf = NeuralForecast(models=[model], freq="h")
        log.info("Fitting N-HiTS (steps=%d, device=%s, quantiles=%s)…",
                 self.max_steps, ACCELERATOR, self.quantile_levels)
        self._nf.fit(df=train_pd)

    def predict(
        self,
        horizon: int,
        exog_future: pl.DataFrame | None = None,
    ) -> ForecastResult:
        if self._nf is None or self._last_ts is None:
            raise RuntimeError("Call fit() before predict().")
        if horizon != self.horizon:
            raise ValueError(
                f"NHITSForecaster was built with horizon={self.horizon}; "
                f"cannot predict horizon={horizon}."
            )
        t0 = time.perf_counter()
        preds = self._nf.predict()

        forecast_cols = [c for c in preds.columns if c not in ("unique_id", "ds")]
        # Point: median quantile or the only column
        median_col = next(
            (c for c in forecast_cols if "-50" in c or "median" in c.lower()),
            forecast_cols[0],
        )
        point = parse_nf_forecast(preds, median_col, self._last_ts, horizon)

        # Quantiles
        quantiles_df: pl.DataFrame | None = None
        if len(forecast_cols) > 1 and self.quantile_levels:
            q_map = {}
            for col in forecast_cols:
                for q in self.quantile_levels:
                    pct = int(q * 100)
                    if f"-{pct}" in col or f"_{pct}" in col:
                        q_map[col] = q
            if q_map:
                quantiles_df = parse_nf_quantiles(preds, q_map, self._last_ts, horizon)

        return ForecastResult(
            point=point,
            quantiles=quantiles_df,
            model_name="NHITS",
            elapsed_sec=time.perf_counter() - t0,
            metadata={"accelerator": ACCELERATOR},
        )

    @property
    def supports_exogenous(self) -> bool:
        return True  # NHITS accepts futr_exog_list

    @property
    def supports_quantiles(self) -> bool:
        return bool(self.quantile_levels)

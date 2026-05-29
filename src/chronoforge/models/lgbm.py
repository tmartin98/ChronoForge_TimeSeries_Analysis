"""LightGBM forecaster (mlforecast wrapper) with Optuna HPO.

Features
--------
* Quantile regression (q=0.05, 0.50, 0.95) via three LGBMRegressor instances.
* Quantile crossing guard: output is sorted so q05 ≤ q50 ≤ q95.
* Optuna HPO (`tune()` method) wraps walk-forward CV MASE minimization.

Usage
-----
    from chronoforge.models.lgbm import LightGBMForecaster

    model = LightGBMForecaster()
    model.fit(train_df)            # train_df: timestamp, y, [exog cols]
    result = model.predict(24)

    # Or tune first:
    best_params = model.tune(train_df, n_trials=50, timeout=3600)
    model = LightGBMForecaster(**best_params)
    model.fit(train_df)
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import polars as pl

from chronoforge.models.base import BaseForecaster, ForecastResult

log = logging.getLogger(__name__)

_DEFAULT_LAGS = [1, 24, 168]
_DEFAULT_DATE_FEATURES = ["hour", "dayofweek", "month"]

# Default hyperparameters (conservative, no HPO)
_DEFAULT_PARAMS: dict[str, Any] = {
    "num_leaves": 63,
    "learning_rate": 0.05,
    "min_child_samples": 20,
    "feature_fraction": 0.8,
    "n_estimators": 300,
    "verbose": -1,
}


def _to_mlforecast_df(df: pl.DataFrame) -> "pd.DataFrame":  # type: ignore[name-defined]
    """Convert Polars DataFrame to mlforecast long format."""
    import pandas as pd  # noqa: PLC0415

    pdf = df.to_pandas()
    pdf = pdf.rename(columns={"timestamp": "ds", "y": "y"})
    if "unique_id" not in pdf.columns:
        pdf["unique_id"] = "series_0"
    pdf["ds"] = pd.to_datetime(pdf["ds"], utc=True)
    # mlforecast wants ds as timezone-naive for freq inference in some versions
    pdf["ds"] = pdf["ds"].dt.tz_convert(None)
    return pdf[["unique_id", "ds", "y"] + [c for c in pdf.columns
                                            if c not in ("unique_id", "ds", "y")]]


class LightGBMForecaster(BaseForecaster):
    """Quantile LightGBM forecaster via mlforecast.

    Parameters
    ----------
    lags:
        Lag features to generate (hours).
    date_features:
        Date part features: any of ``hour``, ``dayofweek``, ``month``.
    quantiles:
        Alpha values for quantile regression. Middle value is the point forecast.
    lgbm_params:
        LightGBM hyperparameters (override defaults).
    """

    def __init__(
        self,
        lags: list[int] = _DEFAULT_LAGS,
        date_features: list[str] = _DEFAULT_DATE_FEATURES,
        quantiles: tuple[float, ...] = (0.05, 0.50, 0.95),
        **lgbm_params: Any,
    ) -> None:
        self.lags = lags
        self.date_features = date_features
        self.quantiles = quantiles
        self._params = {**_DEFAULT_PARAMS, **lgbm_params}
        self._fcst = None
        self._last_ts = None

    # ------------------------------------------------------------------

    def fit(self, train: pl.DataFrame, **kwargs) -> None:
        import lightgbm as lgb  # noqa: PLC0415
        from mlforecast import MLForecast  # noqa: PLC0415

        train_pd = _to_mlforecast_df(train)
        self._last_ts = train["timestamp"].max()

        models = {
            f"lgbm_q{int(q * 100):02d}": lgb.LGBMRegressor(
                objective="quantile",
                alpha=q,
                **self._params,
            )
            for q in self.quantiles
        }

        self._fcst = MLForecast(
            models=models,
            freq="h",
            lags=self.lags,
            date_features=self.date_features,
        )
        log.info("Fitting LightGBM quantile models (q=%s)…", self.quantiles)
        self._fcst.fit(train_pd)

    def predict(
        self,
        horizon: int,
        exog_future: pl.DataFrame | None = None,
    ) -> ForecastResult:
        if self._fcst is None or self._last_ts is None:
            raise RuntimeError("Call fit() before predict().")
        t0 = time.perf_counter()

        from datetime import timedelta  # noqa: PLC0415

        kwargs: dict[str, Any] = {}
        if exog_future is not None:
            kwargs["X_df"] = _to_mlforecast_df(exog_future)

        preds = self._fcst.predict(h=horizon, **kwargs)

        q_cols = sorted(c for c in preds.columns if c.startswith("lgbm_q"))
        q_vals = preds[q_cols].values  # shape (horizon, n_quantiles)
        # Sort quantiles per row to prevent crossing
        q_vals = np.sort(q_vals, axis=1)

        last_ts = self._last_ts
        timestamps = [last_ts + timedelta(hours=h) for h in range(1, horizon + 1)]

        # Identify the median column index
        median_idx = len(self.quantiles) // 2
        y_hat = q_vals[:, median_idx].tolist()
        point = pl.DataFrame({"timestamp": timestamps, "y_hat": y_hat})

        # Build quantile DataFrame
        q_names = [f"q_{q:.2f}" for q in sorted(self.quantiles)]
        quantile_data: dict[str, list] = {"timestamp": timestamps}
        for i, qn in enumerate(q_names):
            quantile_data[qn] = q_vals[:, i].tolist()
        quantiles_df = pl.DataFrame(quantile_data)

        return ForecastResult(
            point=point,
            quantiles=quantiles_df,
            model_name="LightGBM_quantile",
            elapsed_sec=time.perf_counter() - t0,
        )

    @property
    def supports_exogenous(self) -> bool:
        return True

    @property
    def supports_quantiles(self) -> bool:
        return True

    # ------------------------------------------------------------------
    # Optuna HPO
    # ------------------------------------------------------------------

    def tune(
        self,
        train: pl.DataFrame,
        n_trials: int = 50,
        timeout: int = 3600,
        horizon: int = 24,
        n_origins: int = 5,
    ) -> dict[str, Any]:
        """Run Optuna study to minimise walk-forward MASE.

        Parameters
        ----------
        train:
            Training DataFrame (timestamp, y).
        n_trials:
            Number of Optuna trials.
        timeout:
            Max seconds for the entire study.
        horizon:
            Forecast horizon for CV.
        n_origins:
            Number of walk-forward origins.

        Returns
        -------
        Best hyperparameter dict (can be passed as **lgbm_params).
        """
        import optuna  # noqa: PLC0415

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        from chronoforge.evaluation.splitter import walk_forward_mase  # noqa: PLC0415

        def objective(trial: "optuna.Trial") -> float:  # type: ignore[name-defined]
            params: dict[str, Any] = {
                "num_leaves": trial.suggest_int("num_leaves", 16, 256),
                "learning_rate": trial.suggest_float("lr", 0.01, 0.3, log=True),
                "min_child_samples": trial.suggest_int("min_child", 5, 100),
                "feature_fraction": trial.suggest_float("feat_frac", 0.5, 1.0),
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            }
            candidate = LightGBMForecaster(
                lags=self.lags,
                date_features=self.date_features,
                quantiles=self.quantiles,
                **params,
            )
            return walk_forward_mase(candidate, train, n_origins=n_origins, horizon=horizon)

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)
        best = study.best_params
        log.info("Optuna best params: %s  (MASE=%.4f)", best, study.best_value)
        return best

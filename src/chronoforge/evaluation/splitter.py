"""Walk-forward cross-validation splitter and evaluation metrics.

Walk-forward (expanding window) is the correct CV strategy for time series —
it avoids look-ahead bias by ensuring the model always trains on past data
and evaluates on future data, matching the real production scenario.
"""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import TYPE_CHECKING, Iterator

import numpy as np
import polars as pl

if TYPE_CHECKING:
    from chronoforge.models.base import BaseForecaster

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Walk-forward splitter
# ---------------------------------------------------------------------------


def walk_forward_splits(
    df: pl.DataFrame,
    n_origins: int,
    horizon: int,
    step: int | None = None,
    timestamp_col: str = "timestamp",
) -> Iterator[tuple[pl.DataFrame, pl.DataFrame]]:
    """Generate (train, test) pairs using a walk-forward expanding window.

    Parameters
    ----------
    df:
        Full time series DataFrame with ``timestamp_col``.
    n_origins:
        Number of evaluation origins to generate.
    horizon:
        Forecast horizon in hours.
    step:
        Hours between successive origins. Defaults to ``horizon``.
    timestamp_col:
        Name of the timestamp column.

    Yields
    ------
    (train_df, test_df) pairs where train_end < test_start always holds.
    """
    if step is None:
        step = horizon

    end_ts = df[timestamp_col].max()

    for i in range(n_origins):
        origin = end_ts - timedelta(hours=step * i + horizon)
        train = df.filter(pl.col(timestamp_col) <= origin)
        test = df.filter(
            (pl.col(timestamp_col) > origin)
            & (pl.col(timestamp_col) <= origin + timedelta(hours=horizon))
        )
        if len(train) == 0 or len(test) == 0:
            log.debug("Skipping origin %d: empty split.", i)
            continue
        yield train, test


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def mase(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray,
    period: int = 24,
) -> float:
    """Mean Absolute Scaled Error.

    MASE = MAE(forecast) / MAE(seasonal_naive_insample)

    A value < 1 means the model beats a seasonal naive baseline.

    Parameters
    ----------
    y_true:
        Actual values for the forecast horizon.
    y_pred:
        Model point forecasts for the same horizon.
    y_train:
        In-sample training series (used to compute naive benchmark MAE).
    period:
        Seasonal period (24 for hourly data with daily seasonality).
    """
    mae_forecast = float(np.mean(np.abs(y_true - y_pred)))
    naive_errors = np.abs(y_train[period:] - y_train[:-period])
    mae_naive = float(np.mean(naive_errors)) if len(naive_errors) > 0 else 1.0
    if mae_naive == 0.0:
        return float("inf")
    return mae_forecast / mae_naive


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric Mean Absolute Percentage Error (0–200% scale)."""
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(denom == 0, 0.0, np.abs(y_true - y_pred) / denom)
    return float(np.mean(ratio) * 100)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    """Pinball (quantile) loss for a single quantile level q."""
    err = y_true - y_pred
    return float(np.mean(np.where(err >= 0, q * err, (q - 1) * err)))


# ---------------------------------------------------------------------------
# Walk-forward evaluation helper
# ---------------------------------------------------------------------------


def walk_forward_mase(
    model: "BaseForecaster",
    df: pl.DataFrame,
    n_origins: int = 5,
    horizon: int = 24,
    period: int = 24,
    target_col: str = "y",
    timestamp_col: str = "timestamp",
) -> float:
    """Fit and evaluate *model* over walk-forward CV, returning mean MASE.

    Used inside the Optuna objective and the training pipeline.

    Parameters
    ----------
    model:
        Any :class:`~chronoforge.models.base.BaseForecaster` instance.
    df:
        Full time series DataFrame.
    n_origins:
        Number of walk-forward origins.
    horizon:
        Forecast horizon (hours).
    period:
        Seasonality period for MASE denominator.
    target_col:
        Column name of the target variable.
    timestamp_col:
        Column name of the timestamp.
    """
    mase_scores: list[float] = []

    for train, test in walk_forward_splits(df, n_origins=n_origins, horizon=horizon):
        try:
            model.fit(train.rename({target_col: "y"}) if target_col != "y" else train)
            result = model.predict(horizon)
        except Exception as exc:  # noqa: BLE001
            log.warning("CV fold failed: %s", exc)
            continue

        y_true = test[target_col].to_numpy()
        y_pred = result.point["y_hat"].to_numpy()[: len(y_true)]
        y_train_arr = train[target_col].to_numpy()

        score = mase(y_true, y_pred, y_train_arr, period=period)
        if np.isfinite(score):
            mase_scores.append(score)

    if not mase_scores:
        return float("inf")

    mean_score = float(np.mean(mase_scores))
    log.debug("walk_forward_mase → %.4f (n=%d)", mean_score, len(mase_scores))
    return mean_score

"""Extended evaluation metrics for ChronoForge benchmark reports.

Supplements the existing ``splitter.py`` metrics (mase, smape, rmse,
pinball_loss) with probabilistic scoring rules and bootstrap CI.

All functions accept plain ``numpy`` arrays; none depend on Polars or
MLflow so they are safe to use in offline analysis scripts.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Probabilistic scoring
# ---------------------------------------------------------------------------


def crps_ensemble(
    y_true: np.ndarray,
    samples: np.ndarray,
) -> float:
    """Mean Continuous Ranked Probability Score over an ensemble.

    Parameters
    ----------
    y_true:
        Observed values, shape ``(n,)``.
    samples:
        Ensemble draws, shape ``(n, n_samples)``.

    Returns
    -------
    float
        Mean CRPS (lower is better).
    """
    from properscoring import crps_ensemble as _crps  # noqa: PLC0415

    return float(_crps(y_true, samples).mean())


def wis(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float,
) -> float:
    """Weighted Interval Score for a single ``(1-alpha)`` prediction interval.

    Equivalent to Winkler score / 2 (some conventions differ; we use the
    WIS formulation from Bracher et al., 2021).

    Parameters
    ----------
    y_true:
        Observed values.
    lower, upper:
        Lower and upper bounds of the ``(1-alpha)`` interval.
    alpha:
        Miscoverage level (e.g. 0.10 for a 90 % interval).

    Returns
    -------
    float
        Mean WIS (lower is better).
    """
    width = upper - lower
    penalty_lo = (2.0 / alpha) * np.maximum(0.0, lower - y_true)
    penalty_hi = (2.0 / alpha) * np.maximum(0.0, y_true - upper)
    return float(np.mean(width + penalty_lo + penalty_hi))


def empirical_coverage(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    """Fraction of observations inside the prediction interval.

    Returns a value in ``[0, 1]``.
    """
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


# ---------------------------------------------------------------------------
# Bootstrap confidence interval
# ---------------------------------------------------------------------------


def bootstrap_metric(
    metric_fn: object,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap confidence interval for any scalar metric function.

    Parameters
    ----------
    metric_fn:
        Callable with signature ``metric_fn(y_true, y_pred) -> float``.
    y_true, y_pred:
        Arrays of equal length.
    n_boot:
        Number of bootstrap resamples.
    ci_level:
        Confidence level (default 0.95 → 95 % CI).
    seed:
        Random seed for reproducibility.

    Returns
    -------
    (point_estimate, ci_lo, ci_hi)
        Point estimate on the original data + bootstrap CI bounds.
    """
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"y_true and y_pred must have the same length, "
            f"got {len(y_true)} vs {len(y_pred)}."
        )
    rng = np.random.default_rng(seed)
    n = len(y_true)

    point = float(metric_fn(y_true, y_pred))  # type: ignore[operator]

    scores: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores.append(float(metric_fn(y_true[idx], y_pred[idx])))  # type: ignore[operator]

    tail = (1.0 - ci_level) / 2.0
    ci_lo, ci_hi = float(np.quantile(scores, tail)), float(np.quantile(scores, 1.0 - tail))
    return point, ci_lo, ci_hi


# ---------------------------------------------------------------------------
# Per-horizon breakdown
# ---------------------------------------------------------------------------


def per_horizon_mae(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> np.ndarray:
    """MAE at each forecast step along the horizon dimension.

    Parameters
    ----------
    y_true, y_pred:
        Arrays of shape ``(n_origins, horizon)``.

    Returns
    -------
    np.ndarray of shape ``(horizon,)``
    """
    if y_true.ndim == 1:
        # Single origin — treat as (1, horizon)
        return np.abs(y_true - y_pred)
    return np.mean(np.abs(y_true - y_pred), axis=0)


# ---------------------------------------------------------------------------
# Per-regime breakdown
# ---------------------------------------------------------------------------


def regime_mask_peak(hours: np.ndarray) -> np.ndarray:
    """Boolean mask for peak hours (18–22 h, inclusive)."""
    return (hours >= 18) & (hours <= 22)


def regime_mask_offpeak(hours: np.ndarray) -> np.ndarray:
    """Boolean mask for off-peak hours (02–05 h, inclusive)."""
    return (hours >= 2) & (hours <= 5)


def regime_mask_winter(months: np.ndarray) -> np.ndarray:
    """Boolean mask for DJF winter months (12, 1, 2)."""
    return (months == 12) | (months == 1) | (months == 2)


def regime_mask_summer(months: np.ndarray) -> np.ndarray:
    """Boolean mask for JJA summer months (6, 7, 8)."""
    return (months >= 6) & (months <= 8)


def regime_breakdown(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    timestamps: "np.ndarray[np.datetime64] | None" = None,
) -> dict[str, dict[str, float]]:
    """Compute MAE per market regime.

    Parameters
    ----------
    y_true, y_pred:
        Flat arrays of observations and predictions.
    timestamps:
        ``numpy`` datetime64 array aligned to y_true/y_pred.
        When provided, splits by hour-of-day and month-of-year.
        When ``None``, only returns a single "all" regime.

    Returns
    -------
    dict mapping regime name → {"mae": float, "n": int}
    """
    result: dict[str, dict[str, float]] = {
        "all": {
            "mae": float(np.mean(np.abs(y_true - y_pred))),
            "n": float(len(y_true)),
        }
    }
    if timestamps is None:
        return result

    ts = timestamps.astype("datetime64[h]")
    hours = (ts - ts.astype("datetime64[D]")).astype(int) % 24
    months = (ts.astype("datetime64[M]").astype(int) % 12) + 1

    for name, mask in [
        ("peak", regime_mask_peak(hours)),
        ("offpeak", regime_mask_offpeak(hours)),
        ("winter", regime_mask_winter(months)),
        ("summer", regime_mask_summer(months)),
    ]:
        if mask.any():
            result[name] = {
                "mae": float(np.mean(np.abs(y_true[mask] - y_pred[mask]))),
                "n": float(mask.sum()),
            }
    return result

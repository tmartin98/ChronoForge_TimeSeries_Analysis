"""Synthetic time series data for fast unit tests (never use for eval)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def synthetic_hourly(
    n_hours: int = 8760,
    seasonal_period: int = 24,
    ar_coef: float = 0.7,
    noise_std: float = 0.1,
    seed: int = 42,
) -> npt.NDArray[np.float64]:
    """Generate synthetic hourly time series with seasonality + AR(1) + trend.

    Parameters
    ----------
    n_hours:
        Number of hourly observations (default 1 year).
    seasonal_period:
        Primary seasonal period in hours (default 24 = daily).
    ar_coef:
        AR(1) coefficient — controls autocorrelation strength.
    noise_std:
        White noise standard deviation.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    Array of shape (n_hours,) with synthetic values.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_hours, dtype=np.float64)

    # Daily + weekly seasonality
    seasonal = np.sin(2 * np.pi * t / seasonal_period) + 0.5 * np.sin(
        2 * np.pi * t / (seasonal_period * 7)
    )

    # AR(1) component
    ar: npt.NDArray[np.float64] = np.zeros(n_hours)
    noise = rng.normal(0, noise_std, size=n_hours)
    for i in range(1, n_hours):
        ar[i] = ar_coef * ar[i - 1] + noise[i]

    # Mild linear trend
    trend = 0.001 * t

    return seasonal + ar + trend

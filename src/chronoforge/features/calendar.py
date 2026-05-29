"""Calendar and Fourier features for time series.

All functions are pure Polars transformations — no side effects, no I/O.
Input DataFrames must have a UTC `timestamp` column (Polars Datetime[us, UTC]).

Target leakage safety
---------------------
Calendar features are derived from the timestamp only, so they are safe
to use at any point in the pipeline without shift(). They describe *when*
a forecast is made, not the target value.
"""

from __future__ import annotations

import math

import polars as pl


def add_calendar(df: pl.DataFrame, country: str = "HU") -> pl.DataFrame:
    """Add basic calendar features derived from the timestamp column.

    Parameters
    ----------
    df:
        DataFrame with a ``timestamp`` column (Datetime, UTC).
    country:
        ISO country code for public holiday calendar (default "HU").

    Returns
    -------
    DataFrame with added columns:
        hour, dow (0=Mon), month, year, is_weekend, is_holiday.
    """
    try:
        import holidays as hol  # type: ignore[import-untyped]
        country_holidays = hol.country_holidays(country)
    except ImportError:
        country_holidays = {}

    df = df.with_columns(
        pl.col("timestamp").dt.hour().alias("hour"),
        pl.col("timestamp").dt.weekday().alias("dow"),       # 0=Mon, 6=Sun
        pl.col("timestamp").dt.month().alias("month"),
        pl.col("timestamp").dt.year().alias("year"),
        pl.col("timestamp").dt.quarter().alias("quarter"),
        (pl.col("timestamp").dt.weekday() >= 5).cast(pl.Int8).alias("is_weekend"),
    )

    # Holiday flag — map_elements is safe here (timestamp-derived, no target info)
    df = df.with_columns(
        pl.col("timestamp")
        .dt.date()
        .map_elements(
            lambda d: int(d in country_holidays),
            return_dtype=pl.Int8,
        )
        .alias("is_holiday")
    )

    return df


def add_fourier(
    df: pl.DataFrame,
    period_hours: int,
    n_terms: int = 2,
    col: str = "hour",
) -> pl.DataFrame:
    """Add Fourier (sin/cos) features for a given seasonal period.

    Helps linear models and LightGBM capture smooth seasonality without
    needing many dummy variables.

    Parameters
    ----------
    df:
        DataFrame containing ``col``.
    period_hours:
        Seasonal period in hours. Use 24 for daily, 168 for weekly.
    n_terms:
        Number of harmonics (sin/cos pairs). Higher = more flexible curve.
    col:
        Column name containing the hour-of-period counter.

    Returns
    -------
    DataFrame with columns ``fourier_{period}h_sin_{k}`` and ``fourier_{period}h_cos_{k}``
    for k in 1..n_terms.
    """
    new_cols = []
    for k in range(1, n_terms + 1):
        angle = 2 * math.pi * k * pl.col(col) / period_hours
        new_cols.append(angle.sin().alias(f"fourier_{period_hours}h_sin_{k}"))
        new_cols.append(angle.cos().alias(f"fourier_{period_hours}h_cos_{k}"))
    return df.with_columns(new_cols)


def add_standard_fourier(df: pl.DataFrame) -> pl.DataFrame:
    """Add the standard ChronoForge Fourier feature set.

    Adds daily (period=24) and weekly (period=168) harmonics.
    Requires ``hour`` and ``dow`` columns (added by add_calendar).
    """
    # Daily seasonality — uses hour column
    df = add_fourier(df, period_hours=24, n_terms=2, col="hour")
    # Weekly seasonality — rescale dow to 0-167 equivalent by using hour offset
    # We create a "hour_of_week" helper, use it, then drop it
    df = df.with_columns(
        (pl.col("dow") * 24 + pl.col("hour")).alias("_hour_of_week")
    )
    df = add_fourier(df, period_hours=168, n_terms=2, col="_hour_of_week")
    return df.drop("_hour_of_week")

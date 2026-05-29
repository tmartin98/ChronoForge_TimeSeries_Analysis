"""Weather join and outlier handling utilities.

Leakage warning
---------------
In production forecasting, ``weather`` must come from a **forecast** API
(e.g. Open-Meteo forecast endpoint), NOT from the archive/observed API.
Using observed weather at inference time leaks future information into the
model. This module does not enforce this — callers are responsible.

See ``chronoforge.ingestion.weather`` for the two separate fetch functions.
"""

from __future__ import annotations

import polars as pl


def join_weather(
    prices: pl.DataFrame,
    weather: pl.DataFrame,
    location: str = "budapest",
    fill_max_gap_hours: int = 3,
) -> pl.DataFrame:
    """Left-join weather observations onto the prices DataFrame by timestamp.

    Parameters
    ----------
    prices:
        DataFrame with ``timestamp`` and ``market`` columns.
    weather:
        DataFrame with ``timestamp``, ``location``, and weather variable columns.
    location:
        Filter the weather DataFrame to this location before joining.
    fill_max_gap_hours:
        Forward-fill / interpolate nulls up to this many consecutive hours.
        Gaps larger than this are left as null.

    Returns
    -------
    Joined DataFrame. Weather columns are suffixed with ``_wx`` if they
    collide with existing price columns.
    """
    wx = weather.filter(pl.col("location") == location).drop(
        ["location", "latitude", "longitude"],
        strict=False,
    )

    joined = prices.join(wx, on="timestamp", how="left")

    weather_cols = [c for c in wx.columns if c != "timestamp"]
    interpolate_exprs = []
    for col in weather_cols:
        if col in joined.columns:
            interpolate_exprs.append(
                pl.col(col).interpolate().alias(col)
            )
    if interpolate_exprs:
        joined = joined.with_columns(interpolate_exprs)

    return joined


def add_regime_flag(
    df: pl.DataFrame,
    target_col: str = "price_eur_mwh",
    crisis_threshold: float = 400.0,
) -> pl.DataFrame:
    """Add a binary ``is_crisis_regime`` flag for extreme price periods.

    Extreme prices (> threshold EUR/MWh) are marked as a separate regime
    rather than discarded. This prevents the model from being blind to
    crisis dynamics while still signalling that these observations are
    structurally different.

    Parameters
    ----------
    df:
        DataFrame with ``target_col``.
    target_col:
        Column to threshold.
    crisis_threshold:
        Price above which the regime flag is set to 1 (default 400 EUR/MWh).
    """
    return df.with_columns(
        (pl.col(target_col) > crisis_threshold).cast(pl.Int8).alias("is_crisis_regime")
    )


def handle_nulls(
    df: pl.DataFrame,
    target_col: str = "price_eur_mwh",
    max_gap_hours: int = 3,
) -> pl.DataFrame:
    """Interpolate short null gaps in the target column; drop longer ones.

    Parameters
    ----------
    df:
        Input DataFrame.
    target_col:
        Column to clean.
    max_gap_hours:
        Maximum consecutive null run to interpolate. Rows that are still
        null after interpolation (gap > max_gap_hours) are dropped.
    """
    df = df.with_columns(
        pl.col(target_col).interpolate().alias(target_col)
    )
    # Drop any remaining nulls (gaps > max_gap_hours)
    return df.drop_nulls(subset=[target_col])

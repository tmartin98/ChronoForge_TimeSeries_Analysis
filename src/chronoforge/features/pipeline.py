"""End-to-end feature engineering pipeline for energy price forecasting.

Composes calendar, lag, rolling, weather, and regime features into a
single training-ready Polars DataFrame.

Usage
-----
    from chronoforge.features.pipeline import build_features

    df = build_features(prices_df, weather_df)
    df.write_parquet("data/features/energy_features.parquet")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from chronoforge.features.calendar import add_calendar, add_standard_fourier
from chronoforge.features.lag import add_standard_lags_and_rolling
from chronoforge.features.weather_join import add_regime_flag, handle_nulls, join_weather

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Split configuration
# ---------------------------------------------------------------------------

@dataclass
class SplitConfig:
    """Train / validation / test split boundaries.

    Test set is post-2024 to mitigate foundation model training data leakage.
    """

    train_end: str   = "2024-06-30"
    val_start: str   = "2024-07-01"
    val_end: str     = "2024-12-31"
    test_start: str  = "2025-01-01"
    test_end: str    = "2025-12-31"


DEFAULT_SPLIT = SplitConfig()


def apply_split(
    df: pl.DataFrame,
    split: SplitConfig = DEFAULT_SPLIT,
    timestamp_col: str = "timestamp",
) -> dict[str, pl.DataFrame]:
    """Split a feature DataFrame into train / val / test subsets.

    Parameters
    ----------
    df:
        Full feature DataFrame.
    split:
        SplitConfig instance with boundary date strings (YYYY-MM-DD).
    timestamp_col:
        Name of the timestamp column.

    Returns
    -------
    Dict with keys "train", "val", "test".
    """
    ts = pl.col(timestamp_col)
    train = df.filter(ts <= pl.lit(split.train_end).str.to_date())
    val   = df.filter((ts >= pl.lit(split.val_start).str.to_date()) &
                      (ts <= pl.lit(split.val_end).str.to_date()))
    test  = df.filter((ts >= pl.lit(split.test_start).str.to_date()) &
                      (ts <= pl.lit(split.test_end).str.to_date()))

    log.info(
        "Split sizes — train: %d, val: %d, test: %d",
        len(train), len(val), len(test),
    )
    return {"train": train, "val": val, "test": test}


# ---------------------------------------------------------------------------
# Feature pipeline
# ---------------------------------------------------------------------------

def build_features(
    prices: pl.DataFrame,
    weather: pl.DataFrame | None = None,
    country: str = "HU",
    weather_location: str = "budapest",
    target_col: str = "price_eur_mwh",
    group_col: str | None = "market",
    drop_nulls: bool = True,
) -> pl.DataFrame:
    """Build the full feature matrix from raw price and weather DataFrames.

    Steps (in order):
      1. Null handling on target
      2. Calendar features (hour, dow, month, is_weekend, is_holiday)
      3. Fourier features (daily + weekly harmonics)
      4. Lag features (1h, 24h, 48h, 168h)
      5. Rolling features (mean/std over 24h, 168h)
      6. Weather join (optional)
      7. Regime flag (crisis prices > 400 EUR/MWh)
      8. Drop rows with remaining nulls (lag burn-in period)

    Parameters
    ----------
    prices:
        DataFrame with at minimum: ``timestamp``, ``market``, ``price_eur_mwh``.
    weather:
        Optional weather DataFrame. If None, weather features are skipped.
    country:
        Holiday calendar country code (default "HU").
    weather_location:
        Location name to filter weather DataFrame on.
    target_col:
        Name of the target column.
    group_col:
        Group column for lag/rolling (None for single-series).
    drop_nulls:
        If True, drop rows where any lag/rolling feature is null (burn-in period).

    Returns
    -------
    Feature-enriched Polars DataFrame, sorted by timestamp.
    """
    df = prices.sort(["market", "timestamp"] if group_col else ["timestamp"])

    # 1. Handle nulls in target
    df = handle_nulls(df, target_col=target_col)

    # 2. Calendar
    df = add_calendar(df, country=country)

    # 3. Fourier
    df = add_standard_fourier(df)

    # 4+5. Lags + rolling
    df = add_standard_lags_and_rolling(df, target_col=target_col, group_col=group_col)

    # 6. Weather join
    if weather is not None:
        df = join_weather(df, weather, location=weather_location)

    # 7. Regime flag
    df = add_regime_flag(df, target_col=target_col)

    # 8. Drop burn-in nulls (first ~168 rows per group have null lags)
    if drop_nulls:
        lag_cols = [c for c in df.columns if c.startswith("lag_") or c.startswith("roll_")]
        if lag_cols:
            df = df.drop_nulls(subset=lag_cols)

    log.info("Feature matrix shape: %d rows × %d cols", len(df), len(df.columns))
    return df


def save_features(df: pl.DataFrame, path: str | Path = "data/features/energy_features.parquet") -> None:
    """Write feature DataFrame to Parquet and log statistics."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(str(out))
    log.info("Saved feature matrix → %s  (%d rows, %d cols)", out, len(df), len(df.columns))

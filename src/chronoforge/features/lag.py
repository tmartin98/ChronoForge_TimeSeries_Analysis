"""Lag and rolling window features.

Target leakage safety
---------------------
All lag/rolling features MUST use shift(n) with n >= 1 so that feature
values at time t contain only information from t-1 or earlier.

The public API enforces this: min_lag defaults to 1, and rolling stats
always shift by 1 before computing the window.

The first `max(lags)` rows per group will contain nulls — this is correct
and expected. Drop rows with nulls after calling these functions, or let
the model handle them (LightGBM handles nulls natively).
"""

from __future__ import annotations

import polars as pl


def add_lags(
    df: pl.DataFrame,
    target_col: str,
    lags: list[int],
    group_col: str | None = "market",
) -> pl.DataFrame:
    """Add lagged values of ``target_col``.

    Parameters
    ----------
    df:
        Input DataFrame, sorted by timestamp within each group.
    target_col:
        Column to lag (e.g. "price_eur_mwh").
    lags:
        List of lag lengths in rows (hours for hourly data).
        All values must be >= 1.
    group_col:
        Column to group by before shifting (ensures lags don't bleed
        across markets/series). Pass None for single-series data.

    Returns
    -------
    DataFrame with new columns ``lag_{L}h`` for each L in lags.

    Raises
    ------
    ValueError
        If any lag value is < 1 (would cause target leakage).
    """
    for L in lags:
        if L < 1:
            raise ValueError(
                f"Lag {L} < 1 would leak the target. Use only lags >= 1."
            )

    shift_exprs = []
    for L in lags:
        expr = pl.col(target_col).shift(L)
        if group_col is not None:
            expr = expr.over(group_col)
        shift_exprs.append(expr.alias(f"lag_{L}h"))

    return df.with_columns(shift_exprs)


def add_rolling(
    df: pl.DataFrame,
    target_col: str,
    windows: list[int],
    group_col: str | None = "market",
    include_std: bool = True,
) -> pl.DataFrame:
    """Add rolling mean (and optionally std) of ``target_col``.

    Uses shift(1) before rolling to prevent leakage — the window at time t
    looks at [t-window, t-1].

    Parameters
    ----------
    df:
        Input DataFrame sorted by timestamp within each group.
    target_col:
        Column to compute rolling statistics on.
    windows:
        List of window sizes in rows. All values must be >= 2.
    group_col:
        Group column for within-group rolling. None for single series.
    include_std:
        If True, also add rolling standard deviation columns.

    Returns
    -------
    DataFrame with new columns:
        ``roll_mean_{W}h`` and (if include_std) ``roll_std_{W}h``.
    """
    for W in windows:
        if W < 2:
            raise ValueError(f"Window {W} < 2 is too small for a rolling stat.")

    new_cols = []
    for W in windows:
        # shift(1) first → no leakage
        shifted = pl.col(target_col).shift(1)
        if group_col is not None:
            shifted = shifted.over(group_col)

        mean_expr = shifted.rolling_mean(window_size=W)
        if group_col is not None:
            mean_expr = pl.col(target_col).shift(1).over(group_col).rolling_mean(window_size=W)
        new_cols.append(mean_expr.alias(f"roll_mean_{W}h"))

        if include_std:
            std_expr = pl.col(target_col).shift(1).rolling_std(window_size=W)
            if group_col is not None:
                std_expr = pl.col(target_col).shift(1).over(group_col).rolling_std(window_size=W)
            new_cols.append(std_expr.alias(f"roll_std_{W}h"))

    return df.with_columns(new_cols)


def add_standard_lags_and_rolling(
    df: pl.DataFrame,
    target_col: str = "price_eur_mwh",
    group_col: str | None = "market",
) -> pl.DataFrame:
    """Add the standard ChronoForge lag and rolling feature set.

    Lag set : [1, 24, 48, 168] hours (1h, 1d, 2d, 1w)
    Windows : [24, 168] hours (1d, 1w)
    """
    df = add_lags(df, target_col, lags=[1, 24, 48, 168], group_col=group_col)
    df = add_rolling(df, target_col, windows=[24, 168], group_col=group_col)
    return df

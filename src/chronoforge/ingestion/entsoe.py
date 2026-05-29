"""ENTSO-E Transparency Platform client.

Fetches day-ahead electricity prices for EU bidding zones.
Uses tenacity for exponential-backoff retry on rate-limit errors.

⚠️  Requires ENTSOE_API_KEY environment variable (free registration at
    transparency.entsoe.eu).
"""

from __future__ import annotations

import logging
import os
from datetime import datetime

import polars as pl
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

log = logging.getLogger(__name__)

# Bidding zone EIC codes — extend as needed
MARKET_EIC: dict[str, str] = {
    "HU": "10YHU-MAVIR----U",
    "DE": "10Y1001A1001A83F",
    "AT": "10YAT-APG------L",
    "CZ": "10YCZ-CEPS-----N",
    "SK": "10YSK-SEPS-----K",
    "RO": "10YRO-TEL------P",
}


def _make_client(api_key: str) -> object:
    """Import EntsoePandasClient lazily so the module is importable without the lib."""
    try:
        from entsoe import EntsoePandasClient  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "entsoe-py is required: uv add entsoe-py"
        ) from exc
    return EntsoePandasClient(api_key=api_key)


@retry(
    retry=retry_if_exception_type(Exception),
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=30, max=300),
    before_sleep=before_sleep_log(log, logging.WARNING),
    reraise=True,
)
def fetch_day_ahead(
    market: str,
    start: datetime,
    end: datetime,
    api_key: str | None = None,
) -> pl.DataFrame:
    """Fetch hourly day-ahead prices from ENTSO-E.

    Parameters
    ----------
    market:
        ISO country code, e.g. "HU", "DE", "AT".
    start:
        Start datetime (UTC-aware or naive-treated-as-UTC).
    end:
        End datetime (UTC-aware or naive-treated-as-UTC).
    api_key:
        ENTSO-E API token. Falls back to ENTSOE_API_KEY env var.

    Returns
    -------
    Polars DataFrame with columns:
        timestamp (Datetime[UTC]), market (String), price_eur_mwh (Float64).

    Raises
    ------
    ValueError
        If the market code is unknown or the API key is missing.
    """
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("pandas is required as a bridge for entsoe-py") from exc

    key = api_key or os.environ.get("ENTSOE_API_KEY", "")
    if not key:
        raise ValueError(
            "ENTSO-E API key not found. Set ENTSOE_API_KEY environment variable "
            "or pass api_key= explicitly."
        )

    eic = MARKET_EIC.get(market.upper())
    if eic is None:
        raise ValueError(
            f"Unknown market code '{market}'. "
            f"Supported: {sorted(MARKET_EIC.keys())}"
        )

    client = _make_client(key)
    ts_start = pd.Timestamp(start, tz="UTC")
    ts_end = pd.Timestamp(end, tz="UTC")

    log.info("Fetching ENTSO-E %s (%s) %s → %s", market, eic, ts_start.date(), ts_end.date())

    # query_day_ahead_prices returns a pandas Series indexed by Timestamp
    series = client.query_day_ahead_prices(eic, start=ts_start, end=ts_end)  # type: ignore[attr-defined]
    df_pd = series.reset_index()
    df_pd.columns = pd.Index(["timestamp", "price_eur_mwh"])

    return (
        pl.from_pandas(df_pd)
        .with_columns(
            pl.col("timestamp").dt.convert_time_zone("UTC"),
            pl.lit(market.upper()).alias("market"),
        )
        .select(["timestamp", "market", "price_eur_mwh"])
    )

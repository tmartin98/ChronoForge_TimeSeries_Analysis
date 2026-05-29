"""Prefect daily ingestion flow.

Ingests ENTSO-E day-ahead prices and Open-Meteo weather for all configured
markets/locations. Designed to run daily (e.g. triggered by GitHub Actions
or a Prefect deployment schedule).

Usage
-----
    uv run python -m chronoforge.pipelines.ingest_flow
"""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import date, datetime, timedelta, timezone

import polars as pl
from prefect import flow, task
from prefect.logging import get_run_logger

from chronoforge.ingestion.entsoe import MARKET_EIC, fetch_day_ahead
from chronoforge.ingestion.weather import fetch_weather_archive, fetch_weather_forecast
from chronoforge.storage.duckdb_io import connect, ensure_schema, upsert_prices, upsert_weather

log = logging.getLogger(__name__)

# --- Configuration -----------------------------------------------------------
MARKETS = ["HU", "DE", "AT"]
WEATHER_LOCATIONS = [
    {"location": "budapest", "lat": 47.4979, "lon": 19.0402},
    {"location": "vienna",   "lat": 48.2082, "lon": 16.3738},
    {"location": "berlin",   "lat": 52.5200, "lon": 13.4050},
]
DB_PATH = os.environ.get("CHRONOFORGE_DB", "data/curated/chronoforge.duckdb")

# Day-ahead runs at ~13:00 CET; safe to ingest yesterday + today at midnight
def _yesterday() -> datetime:
    return datetime.now(tz=timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0
    ) - timedelta(days=1)


def _today_end() -> datetime:
    return datetime.now(tz=timezone.utc).replace(
        hour=23, minute=0, second=0, microsecond=0
    )


# --- Tasks -------------------------------------------------------------------

@task(name="ingest-entsoe", retries=3, retry_delay_seconds=90, log_prints=True)
def ingest_entsoe(market: str, start: datetime, end: datetime) -> int:
    """Fetch and store ENTSO-E prices for one market."""
    logger = get_run_logger()
    api_key = os.environ.get("ENTSOE_API_KEY", "")
    if not api_key:
        logger.warning("ENTSOE_API_KEY not set — skipping market %s", market)
        return 0

    df = fetch_day_ahead(market, start, end, api_key=api_key)
    con = connect(DB_PATH)
    ensure_schema(con)
    n = upsert_prices(con, df)
    con.close()
    logger.info("Ingested %d rows for %s", n, market)
    return n


@task(name="ingest-weather", retries=2, retry_delay_seconds=30, log_prints=True)
def ingest_weather(location: str, lat: float, lon: float, forecast_only: bool = True) -> int:
    """Fetch and store weather data for one location."""
    logger = get_run_logger()

    if forecast_only:
        df = asyncio.run(fetch_weather_forecast(lat, lon, days_ahead=2, location=location))
    else:
        yesterday = (date.today() - timedelta(days=1))
        df = asyncio.run(
            fetch_weather_archive(lat, lon, yesterday, yesterday, location=location)
        )

    con = connect(DB_PATH)
    ensure_schema(con)
    n = upsert_weather(con, df)
    con.close()
    logger.info("Ingested %d weather rows for %s", n, location)
    return n


# --- Flow --------------------------------------------------------------------

@flow(name="daily-ingest", log_prints=True)
def daily_ingest_flow() -> dict[str, int]:
    """Daily ingestion flow: ENTSO-E prices + Open-Meteo weather.

    Returns a dict mapping task names to row counts.
    """
    start = _yesterday()
    end = _today_end()
    results: dict[str, int] = {}

    for market in MARKETS:
        n = ingest_entsoe(market, start, end)
        results[f"entsoe_{market}"] = n

    for loc in WEATHER_LOCATIONS:
        n = ingest_weather(loc["location"], loc["lat"], loc["lon"])
        results[f"weather_{loc['location']}"] = n

    total = sum(results.values())
    print(f"Daily ingest complete — {total} total rows written.")
    return results


if __name__ == "__main__":
    daily_ingest_flow()

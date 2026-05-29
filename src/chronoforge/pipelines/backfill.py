"""Backfill CLI — downloads historical ENTSO-E + Open-Meteo data in monthly chunks.

Usage
-----
    uv run python -m chronoforge.pipelines.backfill --start 2018-01-01 --end 2025-12-31
    uv run python -m chronoforge.pipelines.backfill --start 2018-01-01 --end 2025-12-31 --skip-weather
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from datetime import date, timedelta

from chronoforge.ingestion.entsoe import MARKET_EIC, fetch_day_ahead
from chronoforge.ingestion.weather import fetch_weather_archive
from chronoforge.pipelines.ingest_flow import MARKETS, WEATHER_LOCATIONS
from chronoforge.storage.duckdb_io import connect, ensure_schema, upsert_prices, upsert_weather

log = logging.getLogger(__name__)


def _month_chunks(start: date, end: date) -> list[tuple[date, date]]:
    """Split a date range into monthly (or smaller) chunks."""
    chunks: list[tuple[date, date]] = []
    current = start
    while current <= end:
        # End of current month
        if current.month == 12:
            month_end = date(current.year + 1, 1, 1) - timedelta(days=1)
        else:
            month_end = date(current.year, current.month + 1, 1) - timedelta(days=1)
        chunk_end = min(month_end, end)
        chunks.append((current, chunk_end))
        current = chunk_end + timedelta(days=1)
    return chunks


def backfill_prices(start: date, end: date, db_path: str, api_key: str) -> None:
    """Download and store ENTSO-E prices in monthly chunks."""
    from datetime import datetime, timezone

    con = connect(db_path)
    ensure_schema(con)

    for chunk_start, chunk_end in _month_chunks(start, end):
        dt_start = datetime(chunk_start.year, chunk_start.month, chunk_start.day, tzinfo=timezone.utc)
        dt_end   = datetime(chunk_end.year,   chunk_end.month,   chunk_end.day, 23, tzinfo=timezone.utc)
        for market in MARKETS:
            try:
                df = fetch_day_ahead(market, dt_start, dt_end, api_key=api_key)
                n = upsert_prices(con, df)
                log.info("[%s] %s→%s: %d rows", market, chunk_start, chunk_end, n)
            except Exception as exc:
                log.error("[%s] %s→%s FAILED: %s", market, chunk_start, chunk_end, exc)

    con.close()


async def _backfill_weather_chunk(
    chunk_start: date, chunk_end: date, db_path: str
) -> None:
    con = connect(db_path)
    ensure_schema(con)
    for loc in WEATHER_LOCATIONS:
        try:
            df = await fetch_weather_archive(
                loc["lat"], loc["lon"], chunk_start, chunk_end, location=loc["location"]
            )
            n = upsert_weather(con, df)
            log.info("[weather/%s] %s→%s: %d rows", loc["location"], chunk_start, chunk_end, n)
        except Exception as exc:
            log.error("[weather/%s] %s→%s FAILED: %s", loc["location"], chunk_start, chunk_end, exc)
    con.close()


def backfill_weather(start: date, end: date, db_path: str) -> None:
    """Download and store Open-Meteo historical weather in monthly chunks."""
    for chunk_start, chunk_end in _month_chunks(start, end):
        asyncio.run(_backfill_weather_chunk(chunk_start, chunk_end, db_path))


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="ChronoForge historical data backfill")
    parser.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--end",   required=True, help="End date YYYY-MM-DD")
    parser.add_argument("--db",    default=os.environ.get("CHRONOFORGE_DB", "data/curated/chronoforge.duckdb"))
    parser.add_argument("--skip-energy",  action="store_true", help="Skip ENTSO-E price backfill")
    parser.add_argument("--skip-weather", action="store_true", help="Skip weather backfill")
    args = parser.parse_args()

    try:
        start = date.fromisoformat(args.start)
        end   = date.fromisoformat(args.end)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    if start > end:
        print("Error: --start must be before --end", file=sys.stderr)
        sys.exit(1)

    api_key = os.environ.get("ENTSOE_API_KEY", "")

    if not args.skip_energy:
        if not api_key:
            print("Warning: ENTSOE_API_KEY not set — skipping energy backfill.")
        else:
            log.info("Starting energy backfill %s → %s", start, end)
            backfill_prices(start, end, args.db, api_key)

    if not args.skip_weather:
        log.info("Starting weather backfill %s → %s", start, end)
        backfill_weather(start, end, args.db)

    log.info("Backfill complete.")


if __name__ == "__main__":
    main()

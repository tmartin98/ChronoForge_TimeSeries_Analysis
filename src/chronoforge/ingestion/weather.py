"""Open-Meteo weather data client.

Provides two functions:
- fetch_weather_archive: historical data for backfill (uses archive API).
- fetch_weather_forecast: future data for production pipelines.

⚠️  NEVER use fetch_weather_archive in production forecasting — it leaks
    future observations into the feature set. Production pipelines MUST
    call fetch_weather_forecast() so only genuinely available forecast data
    is used as model input.

No API key required.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

import httpx
import polars as pl

log = logging.getLogger(__name__)

_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

_HOURLY_VARS = ",".join([
    "temperature_2m",
    "wind_speed_10m",
    "shortwave_radiation",
    "cloud_cover",
])


def _parse_hourly(
    j: dict[str, Any],
    location: str,
    lat: float,
    lon: float,
) -> pl.DataFrame:
    """Parse the Open-Meteo hourly JSON block into a Polars DataFrame."""
    hourly: dict[str, Any] = j["hourly"]
    df = pl.DataFrame(hourly)

    # API returns "time"; rename to canonical "timestamp"
    if "time" in df.columns:
        df = df.rename({"time": "timestamp"})

    return df.with_columns(
        pl.col("timestamp")
        .str.to_datetime(format="%Y-%m-%dT%H:%M", time_unit="us")
        .dt.replace_time_zone("UTC"),
        pl.lit(location).alias("location"),
        pl.lit(lat).alias("latitude"),
        pl.lit(lon).alias("longitude"),
    )


async def fetch_weather_archive(
    lat: float,
    lon: float,
    start: date,
    end: date,
    location: str = "default",
) -> pl.DataFrame:
    """Fetch historical weather from Open-Meteo archive API.

    ⚠️  Backfill / EDA only — do NOT call from production forecast pipelines.
       The archive API only has data up to ~5 days ago.

    Parameters
    ----------
    lat, lon:
        Geographic coordinates.
    start, end:
        Date range (inclusive).
    location:
        Symbolic name stored as a column (e.g. "budapest").

    Returns
    -------
    Polars DataFrame with columns:
        timestamp, location, latitude, longitude,
        temperature_2m, wind_speed_10m, shortwave_radiation, cloud_cover.
    """
    params: dict[str, Any] = {
        "latitude": lat,
        "longitude": lon,
        "start_date": str(start),
        "end_date": str(end),
        "hourly": _HOURLY_VARS,
        "timezone": "UTC",
    }
    log.info("Fetching weather archive for %s (%s → %s)", location, start, end)
    async with httpx.AsyncClient(timeout=60.0) as client:
        r = await client.get(_ARCHIVE_URL, params=params)
        r.raise_for_status()
    return _parse_hourly(r.json(), location, lat, lon)


async def fetch_weather_forecast(
    lat: float,
    lon: float,
    days_ahead: int = 2,
    location: str = "default",
) -> pl.DataFrame:
    """Fetch weather forecast from Open-Meteo — use this in production pipelines.

    Returns hourly forecast values (up to 16 days ahead from today).

    Parameters
    ----------
    lat, lon:
        Geographic coordinates.
    days_ahead:
        Number of future days to fetch (max 16).
    location:
        Symbolic name for the location column.
    """
    params: dict[str, Any] = {
        "latitude": lat,
        "longitude": lon,
        "hourly": _HOURLY_VARS,
        "forecast_days": min(days_ahead, 16),
        "timezone": "UTC",
    }
    log.info("Fetching weather forecast for %s (%d days)", location, days_ahead)
    async with httpx.AsyncClient(timeout=30.0) as client:
        r = await client.get(_FORECAST_URL, params=params)
        r.raise_for_status()
    return _parse_hourly(r.json(), location, lat, lon)

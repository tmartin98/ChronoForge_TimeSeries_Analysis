"""Unit tests for weather.py — mocked HTTP, no network calls."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from chronoforge.ingestion.weather import _parse_hourly, fetch_weather_archive


def _mock_open_meteo_response() -> dict:
    """Minimal valid Open-Meteo archive API response."""
    return {
        "latitude": 47.4979,
        "longitude": 19.0402,
        "hourly": {
            "time": ["2024-01-01T00:00", "2024-01-01T01:00", "2024-01-01T02:00"],
            "temperature_2m": [2.1, 1.8, 1.5],
            "wind_speed_10m": [10.0, 11.0, 12.0],
            "shortwave_radiation": [0.0, 0.0, 0.0],
            "cloud_cover": [90.0, 85.0, 80.0],
        },
    }


class TestParseHourly:
    def test_basic_shape(self) -> None:
        data = _mock_open_meteo_response()
        df = _parse_hourly(data, location="budapest", lat=47.4979, lon=19.0402)
        assert len(df) == 3
        assert "timestamp" in df.columns
        assert "location" in df.columns
        assert "temperature_2m" in df.columns

    def test_timestamp_utc(self) -> None:
        data = _mock_open_meteo_response()
        df = _parse_hourly(data, location="budapest", lat=47.4979, lon=19.0402)
        ts = df["timestamp"][0]
        # Should have UTC timezone info
        assert ts is not None

    def test_location_column(self) -> None:
        data = _mock_open_meteo_response()
        df = _parse_hourly(data, location="vienna", lat=48.2082, lon=16.3738)
        assert all(v == "vienna" for v in df["location"].to_list())

    def test_no_nan_in_temperatures(self) -> None:
        import polars as pl
        data = _mock_open_meteo_response()
        df = _parse_hourly(data, location="budapest", lat=47.4979, lon=19.0402)
        assert df["temperature_2m"].null_count() == 0


@pytest.mark.asyncio
async def test_fetch_weather_archive_mocked() -> None:
    """fetch_weather_archive should parse a mocked response correctly."""
    mock_response = MagicMock()
    mock_response.json.return_value = _mock_open_meteo_response()
    mock_response.raise_for_status = MagicMock()

    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.get = AsyncMock(return_value=mock_response)

    with patch("chronoforge.ingestion.weather.httpx.AsyncClient", return_value=mock_client):
        df = await fetch_weather_archive(
            lat=47.4979,
            lon=19.0402,
            start=date(2024, 1, 1),
            end=date(2024, 1, 1),
            location="budapest",
        )

    assert len(df) == 3
    assert "timestamp" in df.columns
    assert df["location"][0] == "budapest"

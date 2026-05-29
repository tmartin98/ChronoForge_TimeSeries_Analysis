"""Unit tests for Pydantic ingestion schemas."""

from __future__ import annotations

import pytest
from datetime import datetime, timezone

from chronoforge.ingestion.schemas import NHLGameRow, PriceRow, WeatherRow


class TestPriceRow:
    def test_valid(self) -> None:
        row = PriceRow(timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc), market="hu", price_eur_mwh=80.5)
        assert row.market == "HU"  # uppercased by validator

    def test_price_too_high(self) -> None:
        with pytest.raises(ValueError, match="outside valid range"):
            PriceRow(timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc), market="HU", price_eur_mwh=9999.0)

    def test_price_too_low(self) -> None:
        with pytest.raises(ValueError):
            PriceRow(timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc), market="HU", price_eur_mwh=-999.0)

    def test_price_boundary_low(self) -> None:
        # -500 is valid (e.g. negative prices in renewables-heavy markets)
        row = PriceRow(timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc), market="DE", price_eur_mwh=-500.0)
        assert row.price_eur_mwh == -500.0

    def test_price_boundary_high(self) -> None:
        # 4000 covers 2022 energy crisis peak
        row = PriceRow(timestamp=datetime(2022, 8, 26, tzinfo=timezone.utc), market="DE", price_eur_mwh=4000.0)
        assert row.price_eur_mwh == 4000.0

    def test_market_uppercased(self) -> None:
        row = PriceRow(timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc), market="at", price_eur_mwh=50.0)
        assert row.market == "AT"


class TestWeatherRow:
    def test_valid_partial(self) -> None:
        row = WeatherRow(
            timestamp=datetime(2024, 6, 15, 12, tzinfo=timezone.utc),
            location="budapest",
            latitude=47.4979,
            longitude=19.0402,
        )
        assert row.temperature_2m is None  # optional field

    def test_all_fields(self) -> None:
        row = WeatherRow(
            timestamp=datetime(2024, 6, 15, 12, tzinfo=timezone.utc),
            location="vienna",
            latitude=48.2082,
            longitude=16.3738,
            temperature_2m=28.3,
            wind_speed_10m=14.5,
            shortwave_radiation=800.0,
            cloud_cover=20.0,
        )
        assert row.wind_speed_10m == 14.5


class TestNHLGameRow:
    def test_valid(self) -> None:
        row = NHLGameRow(
            game_id=2023020001,
            game_date=datetime(2023, 10, 11),
            season="20232024",
            home_team="TOR",
            away_team="MTL",
            home_score=4,
            away_score=2,
        )
        assert row.home_shots is None

    def test_with_shots(self) -> None:
        row = NHLGameRow(
            game_id=2023020002,
            game_date=datetime(2023, 10, 12),
            season="20232024",
            home_team="BOS",
            away_team="BUF",
            home_score=3,
            away_score=1,
            home_shots=35,
            away_shots=22,
        )
        assert row.home_shots == 35

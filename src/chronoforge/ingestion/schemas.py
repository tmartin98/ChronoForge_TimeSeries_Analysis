"""Pydantic v2 schemas for all ingested data rows.

All timestamps are UTC. Validation enforces domain constraints
(e.g. energy price bounds that cover the 2022 crisis peak).
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, field_validator


class PriceRow(BaseModel):
    """Single hourly day-ahead electricity price observation."""

    timestamp: datetime  # UTC
    market: str          # ISO country code, e.g. "HU", "DE", "AT"
    price_eur_mwh: float

    @field_validator("price_eur_mwh")
    @classmethod
    def validate_price(cls, v: float) -> float:
        """Allow [-500, 4000] EUR/MWh — covers 2022 energy crisis peaks."""
        if not (-500.0 <= v <= 4000.0):
            raise ValueError(
                f"price_eur_mwh {v} is outside valid range [-500, 4000]. "
                "If this is intentional (new market regime), update the bounds."
            )
        return v

    @field_validator("market")
    @classmethod
    def validate_market(cls, v: str) -> str:
        return v.upper()


class WeatherRow(BaseModel):
    """Single hourly weather observation for a named location."""

    timestamp: datetime   # UTC
    location: str         # e.g. "budapest"
    latitude: float
    longitude: float
    temperature_2m: float | None = None      # °C
    wind_speed_10m: float | None = None      # km/h
    shortwave_radiation: float | None = None  # W/m²
    cloud_cover: float | None = None          # %


class NHLGameRow(BaseModel):
    """Single NHL game result (regular season)."""

    game_id: int
    game_date: datetime
    season: str          # e.g. "20232024"
    home_team: str       # 3-letter abbrev, e.g. "TOR"
    away_team: str
    home_score: int
    away_score: int
    home_shots: int | None = None
    away_shots: int | None = None

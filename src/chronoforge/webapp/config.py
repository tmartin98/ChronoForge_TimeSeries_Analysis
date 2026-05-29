"""Flask configuration classes for ChronoForge webapp."""

from __future__ import annotations

import os
from pathlib import Path


class Default:
    """Default (development) configuration."""

    SECRET_KEY: str = os.environ.get("SECRET_KEY", "dev-secret-do-not-use-in-prod")
    DUCKDB_PATH: str = os.environ.get(
        "DUCKDB_PATH",
        str(Path(__file__).resolve().parents[3] / "data" / "curated" / "chronoforge.duckdb"),
    )
    DEFAULT_MARKET: str = os.environ.get("DEFAULT_MARKET", "HU")
    DEFAULT_HORIZON: int = int(os.environ.get("DEFAULT_HORIZON", "24"))
    DEFAULT_LOOKBACK_HOURS: int = int(os.environ.get("DEFAULT_LOOKBACK_HOURS", "168"))
    #: Max rows returned by /api/forecast to keep JSON small
    MAX_FORECAST_ROWS: int = 24 * 7
    DEBUG: bool = False


class Testing:
    """Test configuration — in-memory DB, no secret required."""

    SECRET_KEY: str = "test-secret"
    DUCKDB_PATH: str = ":memory:"
    DEFAULT_MARKET: str = "HU"
    DEFAULT_HORIZON: int = 24
    DEFAULT_LOOKBACK_HOURS: int = 168
    MAX_FORECAST_ROWS: int = 168
    TESTING: bool = True
    DEBUG: bool = False


class Production(Default):
    """Production configuration — all secrets come from env vars."""

    DEBUG: bool = False

    @classmethod
    def validate(cls) -> None:
        """Raise if required env vars are missing."""
        if os.environ.get("SECRET_KEY", "").startswith("dev-"):
            raise RuntimeError("SECRET_KEY must be set in production.")

"""Unit tests for DuckDB storage layer.

All tests use in-memory DuckDB (:memory:) — no files created on disk.
Idempotency is verified by inserting twice and checking row count.
"""

from __future__ import annotations

import datetime

import polars as pl
import pytest

from chronoforge.storage.duckdb_io import (
    connect,
    ensure_schema,
    query,
    upsert_nhl_games,
    upsert_prices,
    upsert_weather,
)


@pytest.fixture()
def mem_con() -> object:
    """In-memory DuckDB connection with schema initialised."""
    con = connect(":memory:")
    ensure_schema(con)
    return con


def _price_df(n: int = 3, market: str = "HU") -> pl.DataFrame:
    base = datetime.datetime(2024, 1, 1, tzinfo=datetime.timezone.utc)
    return pl.DataFrame({
        "timestamp": [base + datetime.timedelta(hours=i) for i in range(n)],
        "market": [market] * n,
        "price_eur_mwh": [80.0 + i for i in range(n)],
    })


class TestEnsureSchema:
    def test_idempotent(self, mem_con: object) -> None:
        # Calling twice must not raise
        ensure_schema(mem_con)  # type: ignore[arg-type]


class TestUpsertPrices:
    def test_insert(self, mem_con: object) -> None:
        n = upsert_prices(mem_con, _price_df(5))  # type: ignore[arg-type]
        assert n == 5

    def test_idempotent(self, mem_con: object) -> None:
        upsert_prices(mem_con, _price_df(3))  # type: ignore[arg-type]
        upsert_prices(mem_con, _price_df(3))  # same rows again
        result = query(mem_con, "SELECT COUNT(*) AS cnt FROM prices")  # type: ignore[arg-type]
        assert result["cnt"][0] == 3  # no duplicates

    def test_update_on_conflict(self, mem_con: object) -> None:
        df1 = _price_df(1)
        df2 = df1.with_columns(pl.lit(999.9).alias("price_eur_mwh"))
        upsert_prices(mem_con, df1)  # type: ignore[arg-type]
        upsert_prices(mem_con, df2)  # type: ignore[arg-type]
        result = query(mem_con, "SELECT price_eur_mwh FROM prices")  # type: ignore[arg-type]
        assert result["price_eur_mwh"][0] == pytest.approx(999.9)

    def test_empty_df(self, mem_con: object) -> None:
        empty = pl.DataFrame({"timestamp": [], "market": [], "price_eur_mwh": []})
        n = upsert_prices(mem_con, empty)  # type: ignore[arg-type]
        assert n == 0


class TestUpsertWeather:
    def test_insert(self, mem_con: object) -> None:
        base = datetime.datetime(2024, 6, 1, tzinfo=datetime.timezone.utc)
        df = pl.DataFrame({
            "timestamp": [base + datetime.timedelta(hours=i) for i in range(4)],
            "location": ["budapest"] * 4,
            "latitude": [47.4979] * 4,
            "longitude": [19.0402] * 4,
            "temperature_2m": [20.0 + i for i in range(4)],
            "wind_speed_10m": [10.0] * 4,
            "shortwave_radiation": [500.0] * 4,
            "cloud_cover": [30.0] * 4,
        })
        n = upsert_weather(mem_con, df)  # type: ignore[arg-type]
        assert n == 4

    def test_idempotent(self, mem_con: object) -> None:
        base = datetime.datetime(2024, 6, 1, tzinfo=datetime.timezone.utc)
        df = pl.DataFrame({
            "timestamp": [base],
            "location": ["budapest"],
            "latitude": [47.4979],
            "longitude": [19.0402],
            "temperature_2m": [22.0],
            "wind_speed_10m": [8.0],
            "shortwave_radiation": [400.0],
            "cloud_cover": [10.0],
        })
        upsert_weather(mem_con, df)  # type: ignore[arg-type]
        upsert_weather(mem_con, df)  # type: ignore[arg-type]
        result = query(mem_con, "SELECT COUNT(*) AS cnt FROM weather_hourly")  # type: ignore[arg-type]
        assert result["cnt"][0] == 1


class TestUpsertNHL:
    def _df(self) -> pl.DataFrame:
        return pl.DataFrame({
            "game_id": [2023020001],
            "game_date": [datetime.date(2023, 10, 11)],
            "season": ["20232024"],
            "home_team": ["TOR"],
            "away_team": ["MTL"],
            "home_score": [4],
            "away_score": [2],
            "home_shots": [35],
            "away_shots": [28],
        })

    def test_insert(self, mem_con: object) -> None:
        n = upsert_nhl_games(mem_con, self._df())  # type: ignore[arg-type]
        assert n == 1

    def test_idempotent(self, mem_con: object) -> None:
        upsert_nhl_games(mem_con, self._df())  # type: ignore[arg-type]
        upsert_nhl_games(mem_con, self._df())  # type: ignore[arg-type]
        result = query(mem_con, "SELECT COUNT(*) AS cnt FROM nhl_games")  # type: ignore[arg-type]
        assert result["cnt"][0] == 1

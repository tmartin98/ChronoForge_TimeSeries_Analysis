"""Unit tests for feature engineering modules.

All tests use synthetic in-memory DataFrames — no file I/O, no network.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import polars as pl
import pytest

from chronoforge.features.calendar import add_calendar, add_fourier, add_standard_fourier
from chronoforge.features.lag import add_lags, add_rolling, add_standard_lags_and_rolling
from chronoforge.features.pipeline import SplitConfig, apply_split, build_features
from chronoforge.features.weather_join import add_regime_flag, handle_nulls, join_weather


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hourly_prices(n: int = 500, market: str = "HU") -> pl.DataFrame:
    """Create a minimal hourly prices DataFrame."""
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    return pl.DataFrame({
        "timestamp": [base + timedelta(hours=i) for i in range(n)],
        "market": [market] * n,
        "price_eur_mwh": [50.0 + (i % 24) * 2.0 for i in range(n)],
    })


# ---------------------------------------------------------------------------
# Calendar tests
# ---------------------------------------------------------------------------

class TestAddCalendar:
    def test_columns_added(self) -> None:
        df = add_calendar(_hourly_prices(48))
        for col in ["hour", "dow", "month", "year", "is_weekend", "is_holiday"]:
            assert col in df.columns

    def test_hour_range(self) -> None:
        df = add_calendar(_hourly_prices(48))
        assert df["hour"].min() >= 0
        assert df["hour"].max() <= 23

    def test_is_weekend_binary(self) -> None:
        df = add_calendar(_hourly_prices(200))
        assert set(df["is_weekend"].unique().to_list()).issubset({0, 1})

    def test_is_holiday_binary(self) -> None:
        df = add_calendar(_hourly_prices(200))
        assert set(df["is_holiday"].unique().to_list()).issubset({0, 1})

    def test_row_count_unchanged(self) -> None:
        prices = _hourly_prices(100)
        df = add_calendar(prices)
        assert len(df) == len(prices)


class TestAddFourier:
    def test_columns_created(self) -> None:
        df = add_calendar(_hourly_prices(48))
        df = add_fourier(df, period_hours=24, n_terms=2, col="hour")
        assert "fourier_24h_sin_1" in df.columns
        assert "fourier_24h_cos_1" in df.columns
        assert "fourier_24h_sin_2" in df.columns
        assert "fourier_24h_cos_2" in df.columns

    def test_values_in_range(self) -> None:
        df = add_calendar(_hourly_prices(48))
        df = add_fourier(df, period_hours=24, n_terms=1, col="hour")
        vals = df["fourier_24h_sin_1"].to_list()
        assert all(-1.0 <= v <= 1.0 for v in vals if v is not None)

    def test_standard_fourier_columns(self) -> None:
        df = add_calendar(_hourly_prices(200))
        df = add_standard_fourier(df)
        assert "fourier_24h_sin_1" in df.columns
        assert "fourier_168h_sin_1" in df.columns


# ---------------------------------------------------------------------------
# Lag tests
# ---------------------------------------------------------------------------

class TestAddLags:
    def test_lag_columns_created(self) -> None:
        df = add_lags(_hourly_prices(200), "price_eur_mwh", [1, 24])
        assert "lag_1h" in df.columns
        assert "lag_24h" in df.columns

    def test_first_row_is_null(self) -> None:
        """First row of lag_1h must be null (no prior data)."""
        df = add_lags(_hourly_prices(200), "price_eur_mwh", [1], group_col=None)
        assert df["lag_1h"][0] is None

    def test_lag_value_correct(self) -> None:
        """lag_1h at row i must equal price at row i-1."""
        df = add_lags(_hourly_prices(200), "price_eur_mwh", [1], group_col=None)
        assert df["lag_1h"][1] == pytest.approx(df["price_eur_mwh"][0])

    def test_zero_lag_raises(self) -> None:
        with pytest.raises(ValueError, match="leak"):
            add_lags(_hourly_prices(50), "price_eur_mwh", [0])

    def test_negative_lag_raises(self) -> None:
        with pytest.raises(ValueError, match="leak"):
            add_lags(_hourly_prices(50), "price_eur_mwh", [-1])


class TestAddRolling:
    def test_rolling_columns_created(self) -> None:
        df = add_rolling(_hourly_prices(200), "price_eur_mwh", [24], group_col=None)
        assert "roll_mean_24h" in df.columns
        assert "roll_std_24h" in df.columns

    def test_no_leakage_first_value_null(self) -> None:
        """Rolling mean at row 0 must be null (no data yet)."""
        df = add_rolling(_hourly_prices(200), "price_eur_mwh", [24], group_col=None)
        assert df["roll_mean_24h"][0] is None

    def test_window_too_small_raises(self) -> None:
        with pytest.raises(ValueError):
            add_rolling(_hourly_prices(50), "price_eur_mwh", [1])


# ---------------------------------------------------------------------------
# Weather join tests
# ---------------------------------------------------------------------------

class TestJoinWeather:
    def _weather_df(self, n: int = 500) -> pl.DataFrame:
        base = datetime(2024, 1, 1, tzinfo=timezone.utc)
        return pl.DataFrame({
            "timestamp": [base + timedelta(hours=i) for i in range(n)],
            "location": ["budapest"] * n,
            "latitude": [47.4979] * n,
            "longitude": [19.0402] * n,
            "temperature_2m": [10.0 + i % 10 for i in range(n)],
            "wind_speed_10m": [8.0] * n,
            "shortwave_radiation": [300.0] * n,
            "cloud_cover": [50.0] * n,
        })

    def test_join_adds_columns(self) -> None:
        prices = _hourly_prices(200)
        weather = self._weather_df(200)
        df = join_weather(prices, weather, location="budapest")
        assert "temperature_2m" in df.columns

    def test_row_count_unchanged(self) -> None:
        prices = _hourly_prices(200)
        df = join_weather(prices, self._weather_df(200))
        assert len(df) == len(prices)


class TestAddRegimeFlag:
    def test_flag_set_for_high_prices(self) -> None:
        df = pl.DataFrame({"price_eur_mwh": [50.0, 200.0, 500.0, 1000.0]})
        df = add_regime_flag(df, crisis_threshold=400.0)
        assert df["is_crisis_regime"].to_list() == [0, 0, 1, 1]

    def test_flag_binary(self) -> None:
        df = pl.DataFrame({"price_eur_mwh": [100.0, 300.0, 600.0]})
        df = add_regime_flag(df)
        assert set(df["is_crisis_regime"].to_list()).issubset({0, 1})


class TestHandleNulls:
    def test_drops_remaining_nulls(self) -> None:
        df = pl.DataFrame({"price_eur_mwh": [1.0, None, None, None, None, 6.0]})
        result = handle_nulls(df, max_gap_hours=2)
        assert result["price_eur_mwh"].null_count() == 0

    def test_short_gaps_filled(self) -> None:
        df = pl.DataFrame({"price_eur_mwh": [10.0, None, 12.0]})
        result = handle_nulls(df, max_gap_hours=3)
        assert result["price_eur_mwh"].null_count() == 0


# ---------------------------------------------------------------------------
# Full pipeline tests
# ---------------------------------------------------------------------------

class TestBuildFeatures:
    def test_no_null_in_target_after_pipeline(self) -> None:
        df = build_features(_hourly_prices(500), group_col=None)
        assert df["price_eur_mwh"].null_count() == 0

    def test_lag_cols_present(self) -> None:
        df = build_features(_hourly_prices(500), group_col=None)
        assert "lag_1h" in df.columns
        assert "lag_24h" in df.columns

    def test_calendar_cols_present(self) -> None:
        df = build_features(_hourly_prices(500), group_col=None)
        assert "hour" in df.columns
        assert "is_weekend" in df.columns

    def test_row_count_reduced_by_burnin(self) -> None:
        """After dropping lag burn-in nulls, row count must be < input."""
        prices = _hourly_prices(500)
        df = build_features(prices, group_col=None)
        assert len(df) < len(prices)

    def test_regime_flag_present(self) -> None:
        df = build_features(_hourly_prices(500), group_col=None)
        assert "is_crisis_regime" in df.columns


class TestApplySplit:
    def test_split_keys(self) -> None:
        df = build_features(_hourly_prices(500), group_col=None)
        splits = apply_split(df)
        assert set(splits.keys()) == {"train", "val", "test"}

    def test_no_overlap(self) -> None:
        df = build_features(_hourly_prices(500), group_col=None)
        splits = apply_split(df)
        train_ts = set(splits["train"]["timestamp"].to_list())
        val_ts   = set(splits["val"]["timestamp"].to_list())
        test_ts  = set(splits["test"]["timestamp"].to_list())
        assert train_ts.isdisjoint(val_ts)
        assert train_ts.isdisjoint(test_ts)
        assert val_ts.isdisjoint(test_ts)

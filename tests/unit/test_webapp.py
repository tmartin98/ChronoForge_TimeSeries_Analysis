"""Unit tests for Sprint 8 — Flask webapp."""

from __future__ import annotations

import datetime
import json

import duckdb
import polars as pl
import pytest

from chronoforge.storage.duckdb_io import (
    ensure_schema,
    upsert_forecasts,
    upsert_model_metrics,
    upsert_prices,
    latest_forecast,
    leaderboard,
    list_markets,
    fetch_history,
    query_p,
)
from chronoforge.webapp.app import create_app


# ---------------------------------------------------------------------------
# App fixture — fresh in-memory DB per test
# ---------------------------------------------------------------------------


@pytest.fixture()
def app(tmp_path):
    db_path = str(tmp_path / "chronoforge_test.duckdb")
    cfg = type("TestCfg", (), {
        "SECRET_KEY": "test",
        "DUCKDB_PATH": db_path,
        "DEFAULT_MARKET": "HU",
        "DEFAULT_HORIZON": 24,
        "DEFAULT_LOOKBACK_HOURS": 168,
        "MAX_FORECAST_ROWS": 168,
        "TESTING": True,
        "DEBUG": False,
    })
    application = create_app(cfg)
    return application


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture()
def mem_con():
    con = duckdb.connect(":memory:")
    ensure_schema(con)
    return con


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_prices(n: int = 48, market: str = "HU") -> pl.DataFrame:
    # Use recent timestamps so fetch_history(lookback_hours=168) finds them
    base = datetime.datetime.now(tz=datetime.timezone.utc) - datetime.timedelta(hours=n)
    return pl.DataFrame({
        "timestamp": [base + datetime.timedelta(hours=i) for i in range(n)],
        "market": [market] * n,
        "price_eur_mwh": [80.0 + i * 0.5 for i in range(n)],
    })


def _make_forecasts(
    n: int = 24,
    market: str = "HU",
    model: str = "naive",
) -> pl.DataFrame:
    base = datetime.datetime(2024, 6, 3, tzinfo=datetime.timezone.utc)
    run_at = datetime.datetime(2024, 6, 3, 0, tzinfo=datetime.timezone.utc)
    return pl.DataFrame({
        "run_at": [run_at] * n,
        "model_name": [model] * n,
        "market": [market] * n,
        "timestamp": [base + datetime.timedelta(hours=i) for i in range(n)],
        "y_hat": [85.0 + i * 0.1 for i in range(n)],
        "lower_90": [80.0 + i * 0.1 for i in range(n)],
        "upper_90": [90.0 + i * 0.1 for i in range(n)],
    })


def _make_metrics(model: str = "naive", market: str = "HU") -> pl.DataFrame:
    return pl.DataFrame({
        "model_name": [model],
        "market": [market],
        "eval_date": [datetime.date.today()],
        "mase": [0.85],
        "smape": [12.3],
        "cov90": [0.91],
        "p95_lat_ms": [5.2],
    })


# ---------------------------------------------------------------------------
# DuckDB IO — forecasts
# ---------------------------------------------------------------------------


class TestUpsertForecasts:
    def test_insert(self, mem_con) -> None:
        n = upsert_forecasts(mem_con, _make_forecasts(24))
        assert n == 24

    def test_idempotent(self, mem_con) -> None:
        df = _make_forecasts(12)
        upsert_forecasts(mem_con, df)
        upsert_forecasts(mem_con, df)
        result = query_p(mem_con, "SELECT COUNT(*) AS cnt FROM forecasts", [])
        assert result["cnt"][0] == 12

    def test_update_y_hat_on_conflict(self, mem_con) -> None:
        df = _make_forecasts(3)
        upsert_forecasts(mem_con, df)
        df2 = df.with_columns(pl.lit(999.9).alias("y_hat"))
        upsert_forecasts(mem_con, df2)
        result = query_p(mem_con, "SELECT y_hat FROM forecasts LIMIT 1", [])
        assert result["y_hat"][0] == pytest.approx(999.9)

    def test_empty_df_returns_zero(self, mem_con) -> None:
        assert upsert_forecasts(mem_con, pl.DataFrame()) == 0


class TestUpsertModelMetrics:
    def test_insert(self, mem_con) -> None:
        n = upsert_model_metrics(mem_con, _make_metrics())
        assert n == 1

    def test_idempotent(self, mem_con) -> None:
        df = _make_metrics()
        upsert_model_metrics(mem_con, df)
        upsert_model_metrics(mem_con, df)
        result = query_p(mem_con, "SELECT COUNT(*) AS cnt FROM model_metrics", [])
        assert result["cnt"][0] == 1

    def test_empty_df_returns_zero(self, mem_con) -> None:
        assert upsert_model_metrics(mem_con, pl.DataFrame()) == 0


# ---------------------------------------------------------------------------
# DuckDB IO — webapp query helpers
# ---------------------------------------------------------------------------


class TestLatestForecast:
    def test_empty_db_returns_empty_df(self, mem_con) -> None:
        result = latest_forecast(mem_con, market="HU")
        assert isinstance(result, pl.DataFrame)
        assert result.is_empty()

    def test_returns_most_recent_run(self, mem_con) -> None:
        upsert_prices(mem_con, _make_prices(48))
        upsert_forecasts(mem_con, _make_forecasts(24, model="naive"))
        result = latest_forecast(mem_con, market="HU")
        assert len(result) == 24
        assert "y_hat" in result.columns

    def test_filter_by_model_name(self, mem_con) -> None:
        upsert_forecasts(mem_con, _make_forecasts(12, model="naive"))
        upsert_forecasts(mem_con, _make_forecasts(12, model="lgbm"))
        result = latest_forecast(mem_con, market="HU", model_name="lgbm")
        assert result["model_name"].unique().to_list() == ["lgbm"]

    def test_ts_column_present(self, mem_con) -> None:
        upsert_forecasts(mem_con, _make_forecasts(6))
        result = latest_forecast(mem_con, market="HU")
        assert "ts" in result.columns


class TestLeaderboard:
    def test_empty_db_returns_empty_df(self, mem_con) -> None:
        result = leaderboard(mem_con)
        assert isinstance(result, pl.DataFrame)
        assert result.is_empty()

    def test_sorted_by_mase_asc(self, mem_con) -> None:
        df = pl.DataFrame({
            "model_name": ["bad_model", "good_model"],
            "market": ["HU", "HU"],
            "eval_date": [datetime.date.today()] * 2,
            "mase": [1.5, 0.6],
            "smape": [20.0, 10.0],
            "cov90": [0.85, 0.91],
            "p95_lat_ms": [100.0, 10.0],
        })
        upsert_model_metrics(mem_con, df)
        result = leaderboard(mem_con, window_days=30)
        assert result["model"][0] == "good_model"

    def test_filter_by_market(self, mem_con) -> None:
        df = pl.DataFrame({
            "model_name": ["m1", "m2"],
            "market": ["HU", "DE"],
            "eval_date": [datetime.date.today()] * 2,
            "mase": [0.8, 0.9],
            "smape": [12.0, 13.0],
            "cov90": [0.9, 0.88],
            "p95_lat_ms": [10.0, 12.0],
        })
        upsert_model_metrics(mem_con, df)
        result = leaderboard(mem_con, market="HU", window_days=30)
        assert len(result) == 1
        assert result["model"][0] == "m1"


class TestListMarkets:
    def test_empty_db_returns_fallback(self, mem_con) -> None:
        result = list_markets(mem_con)
        assert isinstance(result, list)
        assert len(result) > 0  # fallback

    def test_returns_distinct_markets(self, mem_con) -> None:
        upsert_prices(mem_con, _make_prices(10, market="HU"))
        upsert_prices(mem_con, _make_prices(10, market="DE"))
        result = list_markets(mem_con)
        assert "HU" in result
        assert "DE" in result


class TestFetchHistory:
    def test_empty_db_returns_empty_df(self, mem_con) -> None:
        result = fetch_history(mem_con, "HU")
        assert isinstance(result, pl.DataFrame)
        assert result.is_empty()

    def test_returns_y_column(self, mem_con) -> None:
        upsert_prices(mem_con, _make_prices(48))
        result = fetch_history(mem_con, "HU", lookback_hours=168)
        assert "y" in result.columns
        assert "timestamp" in result.columns


# ---------------------------------------------------------------------------
# Models registry
# ---------------------------------------------------------------------------


class TestGetForecaster:
    def test_get_naive(self) -> None:
        from chronoforge.models import get_forecaster
        from chronoforge.models.base import BaseForecaster

        m = get_forecaster("naive")
        assert isinstance(m, BaseForecaster)

    def test_unknown_raises_value_error(self) -> None:
        from chronoforge.models import get_forecaster

        with pytest.raises(ValueError, match="Unknown model"):
            get_forecaster("nonexistent_xyz_model")

    def test_list_model_names_includes_naive(self) -> None:
        from chronoforge.models import list_model_names

        assert "naive" in list_model_names()

    def test_get_forecaster_cached_returns_same_instance(self) -> None:
        from chronoforge.models import get_forecaster_cached

        # Clear cache first
        get_forecaster_cached.cache_clear()
        m1 = get_forecaster_cached("naive")
        m2 = get_forecaster_cached("naive")
        assert m1 is m2


# ---------------------------------------------------------------------------
# Flask routes — view layer
# ---------------------------------------------------------------------------


class TestLandingPage:
    def test_returns_200(self, client) -> None:
        resp = client.get("/")
        assert resp.status_code == 200

    def test_contains_chronoforge(self, client) -> None:
        resp = client.get("/")
        assert b"ChronoForge" in resp.data

    def test_contains_energy_link(self, client) -> None:
        resp = client.get("/")
        assert b"/energy" in resp.data

    def test_contains_nhl_link(self, client) -> None:
        resp = client.get("/")
        assert b"/nhl" in resp.data


class TestDashboard:
    def test_returns_200(self, client) -> None:
        resp = client.get("/energy")
        assert resp.status_code == 200

    def test_contains_forecast_link(self, client) -> None:
        resp = client.get("/energy")
        assert b"/energy/forecast" in resp.data

    def test_contains_leaderboard_section(self, client) -> None:
        resp = client.get("/energy")
        assert b"Leaderboard" in resp.data or b"leaderboard" in resp.data

    def test_empty_db_no_crash(self, client) -> None:
        """Dashboard must render gracefully when DB has no data."""
        resp = client.get("/energy")
        assert resp.status_code == 200


class TestForecastPage:
    def test_returns_200(self, client) -> None:
        resp = client.get("/energy/forecast")
        assert resp.status_code == 200

    def test_contains_model_select(self, client) -> None:
        resp = client.get("/energy/forecast")
        assert b"model-select" in resp.data or b"model" in resp.data

    def test_contains_naive_option(self, client) -> None:
        resp = client.get("/energy/forecast")
        # naive must be listed
        assert b"naive" in resp.data


class TestForecastChartFragment:
    def test_returns_200(self, client) -> None:
        resp = client.get("/energy/forecast/chart?model=naive&market=HU")
        assert resp.status_code == 200

    def test_contains_chart_div(self, client) -> None:
        resp = client.get("/energy/forecast/chart?model=naive&market=HU")
        assert b"forecast-chart" in resp.data


class TestComparePage:
    def test_returns_200(self, client) -> None:
        resp = client.get("/energy/compare")
        assert resp.status_code == 200

    def test_contains_chart(self, client) -> None:
        resp = client.get("/energy/compare?models=naive&models=lgbm&market=HU")
        assert resp.status_code == 200
        assert b"compare-chart" in resp.data


class TestLeaderboardPage:
    def test_returns_200(self, client) -> None:
        resp = client.get("/energy/leaderboard")
        assert resp.status_code == 200

    def test_returns_200_with_window_filter(self, client) -> None:
        resp = client.get("/energy/leaderboard?window=30&market=HU")
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# Flask routes — API layer
# ---------------------------------------------------------------------------


class TestHealthz:
    def test_returns_200(self, client) -> None:
        resp = client.get("/api/healthz")
        assert resp.status_code == 200

    def test_returns_ok_status(self, client) -> None:
        resp = client.get("/api/healthz")
        data = json.loads(resp.data)
        assert data["status"] == "ok"


class TestApiModels:
    def test_returns_200(self, client) -> None:
        resp = client.get("/api/models")
        assert resp.status_code == 200

    def test_returns_list(self, client) -> None:
        resp = client.get("/api/models")
        data = json.loads(resp.data)
        assert isinstance(data, list)
        assert len(data) > 0

    def test_contains_naive(self, client) -> None:
        resp = client.get("/api/models")
        data = json.loads(resp.data)
        keys = [m["key"] for m in data]
        assert "naive" in keys


class TestApiForecast:
    def test_missing_history_returns_422(self, client) -> None:
        """No price data in DB → 422 Unprocessable Entity."""
        resp = client.post(
            "/api/forecast",
            data=json.dumps({"model": "naive", "market": "HU", "horizon": 12}),
            content_type="application/json",
        )
        assert resp.status_code == 422

    def test_unknown_model_returns_400(self, client) -> None:
        resp = client.post(
            "/api/forecast",
            data=json.dumps({"model": "does_not_exist", "market": "HU", "horizon": 6}),
            content_type="application/json",
        )
        assert resp.status_code == 400

    def test_invalid_horizon_returns_400(self, client) -> None:
        resp = client.post(
            "/api/forecast",
            data=json.dumps({"model": "naive", "market": "HU", "horizon": 0}),
            content_type="application/json",
        )
        assert resp.status_code == 400

    def test_forecast_with_history(self, app) -> None:
        """Seed the DB with prices, then call /api/forecast successfully."""
        # Seed directly via file DB (shared across requests)
        import duckdb as _duckdb

        db_path = app.config["DUCKDB_PATH"]
        con = _duckdb.connect(db_path)
        ensure_schema(con)
        upsert_prices(con, _make_prices(48, market="HU"))
        con.close()

        client = app.test_client()
        resp = client.post(
            "/api/forecast",
            data=json.dumps({"model": "naive", "market": "HU", "horizon": 6}),
            content_type="application/json",
        )
        assert resp.status_code == 200
        data = json.loads(resp.data)
        assert data["model"] == "naive"
        assert len(data["predictions"]) == 6
        assert "timestamp" in data["predictions"][0]
        assert "y_hat" in data["predictions"][0]

    def test_forecast_response_structure(self, app) -> None:
        import duckdb as _duckdb

        db_path = app.config["DUCKDB_PATH"]
        con = _duckdb.connect(db_path)
        ensure_schema(con)
        upsert_prices(con, _make_prices(48))
        con.close()

        resp = app.test_client().post(
            "/api/forecast",
            data=json.dumps({"model": "naive", "market": "HU", "horizon": 3}),
            content_type="application/json",
        )
        data = json.loads(resp.data)
        for key in ("model", "market", "predictions", "elapsed_sec"):
            assert key in data


# ---------------------------------------------------------------------------
# Chart builder
# ---------------------------------------------------------------------------


class TestBuildForecastChart:
    def test_empty_df_returns_json_string(self) -> None:
        from chronoforge.webapp.chart import build_forecast_chart

        result = build_forecast_chart(pl.DataFrame())
        assert isinstance(result, str)
        parsed = json.loads(result)
        assert "data" in parsed

    def test_non_empty_df_includes_forecast_trace(self) -> None:
        from chronoforge.webapp.chart import build_forecast_chart

        df = pl.DataFrame({
            "ts": [datetime.datetime(2024, 1, 1, i) for i in range(3)],
            "y_hat": [80.0, 82.0, 81.0],
        })
        result = json.loads(build_forecast_chart(df))
        trace_names = [t.get("name") for t in result["data"]]
        assert "Forecast" in trace_names

    def test_ci_trace_added_when_bounds_present(self) -> None:
        from chronoforge.webapp.chart import build_forecast_chart

        df = pl.DataFrame({
            "ts": [datetime.datetime(2024, 1, 1, i) for i in range(3)],
            "y_hat": [80.0, 82.0, 81.0],
            "lower_90": [75.0, 77.0, 76.0],
            "upper_90": [85.0, 87.0, 86.0],
        })
        result = json.loads(build_forecast_chart(df))
        trace_names = [t.get("name") for t in result["data"]]
        assert any("CI" in (n or "") for n in trace_names)


class TestBuildCompareChart:
    def test_returns_json_string(self) -> None:
        from chronoforge.webapp.chart import build_compare_chart

        result = build_compare_chart({})
        assert isinstance(result, str)
        json.loads(result)  # must be valid JSON

    def test_multiple_models_produce_multiple_traces(self) -> None:
        from chronoforge.webapp.chart import build_compare_chart

        df = pl.DataFrame({
            "ts": [datetime.datetime(2024, 1, 1, i) for i in range(3)],
            "y_hat": [80.0, 82.0, 81.0],
        })
        result = json.loads(build_compare_chart({"naive": df, "lgbm": df}))
        assert len(result["data"]) >= 2


# ---------------------------------------------------------------------------
# NHL routes
# ---------------------------------------------------------------------------


class TestNhlDashboard:
    def test_returns_200(self, client) -> None:
        resp = client.get("/nhl")
        assert resp.status_code == 200

    def test_contains_standings_heading(self, client) -> None:
        resp = client.get("/nhl")
        assert b"Standings" in resp.data or b"standings" in resp.data

    def test_empty_db_no_crash(self, client) -> None:
        resp = client.get("/nhl")
        assert resp.status_code == 200


class TestNhlGames:
    def test_returns_200(self, client) -> None:
        resp = client.get("/nhl/games")
        assert resp.status_code == 200

    def test_team_filter_param_accepted(self, client) -> None:
        resp = client.get("/nhl/games?team=TOR")
        assert resp.status_code == 200

    def test_contains_games_heading(self, client) -> None:
        resp = client.get("/nhl/games")
        assert b"Games" in resp.data or b"game" in resp.data.lower()


class TestNhlForecast:
    def test_returns_200(self, client) -> None:
        resp = client.get("/nhl/forecast")
        assert resp.status_code == 200

    def test_contains_team_select(self, client) -> None:
        resp = client.get("/nhl/forecast")
        assert b"team" in resp.data

    def test_stat_param_accepted(self, client) -> None:
        resp = client.get("/nhl/forecast?stat=shots")
        assert resp.status_code == 200

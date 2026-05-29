"""View (HTML-rendering) blueprints for ChronoForge webapp — Energy domain."""

from __future__ import annotations

import logging

from flask import Blueprint, current_app, redirect, render_template, request, url_for

from chronoforge.models import MODEL_DISPLAY_NAMES, list_model_names
from chronoforge.storage import duckdb_io
from chronoforge.webapp.app import get_db
from chronoforge.webapp.chart import build_compare_chart, build_forecast_chart

log = logging.getLogger(__name__)

bp = Blueprint("views", __name__)


# ---------------------------------------------------------------------------
# Landing page  (/)
# ---------------------------------------------------------------------------


@bp.route("/")
def landing() -> str:
    return render_template("landing.html")


# ---------------------------------------------------------------------------
# Energy — Dashboard  (/energy)
# ---------------------------------------------------------------------------


@bp.route("/energy")
def dashboard() -> str:
    con = get_db()
    market: str = current_app.config["DEFAULT_MARKET"]

    latest = duckdb_io.latest_forecast(con, market=market)
    lb = duckdb_io.leaderboard(con, market=market)
    chart_json = build_forecast_chart(latest, title=f"Latest forecast — {market} Day-Ahead")

    leaderboard_rows = lb.to_dicts() if not lb.is_empty() else []

    return render_template(
        "energy/dashboard.html",
        market=market,
        chart_json=chart_json,
        leaderboard=leaderboard_rows,
    )


# ---------------------------------------------------------------------------
# Energy — Forecast form  (/energy/forecast)
# ---------------------------------------------------------------------------


@bp.route("/energy/forecast")
def forecast_form() -> str:
    con = get_db()
    markets = duckdb_io.list_markets(con)
    models = [
        {"key": k, "label": MODEL_DISPLAY_NAMES.get(k, k)}
        for k in list_model_names()
        if k not in ("chronos", "moirai", "timesfm", "timegpt")
    ]
    return render_template("energy/forecast.html", models=models, markets=markets)


@bp.route("/energy/forecast/chart")
def forecast_chart_fragment() -> str:
    """HTMX fragment: re-render just the chart for a selected model/market."""
    model_key: str = request.args.get("model", "naive")
    market: str = request.args.get("market", current_app.config["DEFAULT_MARKET"])
    con = get_db()
    latest = duckdb_io.latest_forecast(con, market=market, model_name=model_key)
    chart_json = build_forecast_chart(latest)
    return render_template("_chart.html", chart_json=chart_json)


# ---------------------------------------------------------------------------
# Energy — Compare  (/energy/compare)
# ---------------------------------------------------------------------------


@bp.route("/energy/compare")
def compare() -> str:
    con = get_db()
    markets = duckdb_io.list_markets(con)
    models = [
        {"key": k, "label": MODEL_DISPLAY_NAMES.get(k, k)}
        for k in list_model_names()
    ]

    selected_models: list[str] = request.args.getlist("models") or ["naive", "lgbm"]
    market: str = request.args.get("market", current_app.config["DEFAULT_MARKET"])

    forecasts = {}
    actual_series = None
    for model_key in selected_models[:4]:
        df = duckdb_io.latest_forecast(con, market=market, model_name=model_key)
        if not df.is_empty():
            forecasts[model_key] = df
            if actual_series is None and "actual" in df.columns:
                actual_series = df["actual"]

    chart_json = build_compare_chart(forecasts, actual=actual_series)
    return render_template(
        "energy/compare.html",
        models=models,
        markets=markets,
        selected_models=selected_models,
        market=market,
        chart_json=chart_json,
    )


# ---------------------------------------------------------------------------
# Energy — Leaderboard  (/energy/leaderboard)
# ---------------------------------------------------------------------------


@bp.route("/energy/leaderboard")
def leaderboard() -> str:
    con = get_db()
    window: int = int(request.args.get("window", 7))
    market: str | None = request.args.get("market")

    lb = duckdb_io.leaderboard(con, market=market or None, window_days=window)
    rows = lb.to_dicts() if not lb.is_empty() else []

    markets = duckdb_io.list_markets(con)
    return render_template(
        "energy/leaderboard.html",
        leaderboard=rows,
        window=window,
        markets=markets,
        selected_market=market or "",
    )


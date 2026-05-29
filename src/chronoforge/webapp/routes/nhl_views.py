"""NHL view blueprints for ChronoForge webapp."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone

import polars as pl
from flask import Blueprint, render_template, request

from chronoforge.models import MODEL_DISPLAY_NAMES, get_forecaster_cached, list_model_names
from chronoforge.storage import duckdb_io
from chronoforge.webapp.app import get_db
from chronoforge.webapp.chart import (
    build_nhl_forecast_chart,
    build_nhl_standings_chart,
    build_nhl_team_chart,
)

log = logging.getLogger(__name__)

bp = Blueprint("nhl", __name__)

_DEFAULT_SEASON = "20242025"

# Models suitable for sparse game series (exclude foundation + heavy DL)
_NHL_EXCLUDED_MODELS = ("chronos", "moirai", "timesfm", "timegpt", "nbeats", "nhits", "patchtst", "tft")


# ---------------------------------------------------------------------------
# NHL — Dashboard / Standings  (/nhl)
# ---------------------------------------------------------------------------


@bp.route("/", strict_slashes=False)
def nhl_dashboard() -> str:
    con = get_db()
    season = request.args.get("season", _DEFAULT_SEASON)
    standings = duckdb_io.nhl_standings(con, season=season)
    standings_chart_json = build_nhl_standings_chart(standings)
    recent = duckdb_io.nhl_recent_games(con, limit=10)

    return render_template(
        "nhl/dashboard.html",
        standings=standings.to_dicts() if not standings.is_empty() else [],
        standings_chart_json=standings_chart_json,
        recent_games=recent.to_dicts() if not recent.is_empty() else [],
        season=season,
    )


# ---------------------------------------------------------------------------
# NHL — Games  (/nhl/games)
# ---------------------------------------------------------------------------


@bp.route("/games", strict_slashes=False)
def nhl_games() -> str:
    con = get_db()
    team: str | None = request.args.get("team") or None
    teams = duckdb_io.list_teams(con)
    games = duckdb_io.nhl_recent_games(con, team=team, limit=50)

    return render_template(
        "nhl/games.html",
        games=games.to_dicts() if not games.is_empty() else [],
        teams=teams,
        selected_team=team or "",
    )


# ---------------------------------------------------------------------------
# NHL — Forecast  (/nhl/forecast)
# ---------------------------------------------------------------------------


@bp.route("/forecast", strict_slashes=False)
def nhl_forecast() -> str:
    con = get_db()
    teams = duckdb_io.list_teams(con)
    models = [
        {"key": k, "label": MODEL_DISPLAY_NAMES.get(k, k)}
        for k in list_model_names()
        if k not in _NHL_EXCLUDED_MODELS
    ]

    team: str = request.args.get("team", teams[0] if teams else "TOR")
    stat: str = request.args.get("stat", "goals")
    model_key: str = request.args.get("model", "naive")
    horizon: int = min(int(request.args.get("horizon", 10)), 30)

    history = duckdb_io.fetch_nhl_team_history(con, team=team, stat=stat)
    history = history.drop_nulls("y")  # shots may be NULL in DB

    # Check if any shots data exists in the DB
    shots_available: bool = (
        con.execute("SELECT 1 FROM nhl_games WHERE home_shots IS NOT NULL LIMIT 1").pl()
        .height > 0
    )

    # History stats for summary card
    hist_stats: dict = {}
    if not history.is_empty():
        y = history["y"]
        hist_stats = {
            "n_games": len(history),
            "avg": round(float(y.mean()), 2),
            "std": round(float(y.std()), 2),
            "min": round(float(y.min()), 1),
            "max": round(float(y.max()), 1),
            "last": round(float(y.tail(1).item()), 1),
            "last_date": str(history["timestamp"].tail(1).item())[:10],
        }

    forecast_df = pl.DataFrame()
    error: str | None = None

    if not history.is_empty():
        try:
            model = get_forecaster_cached(model_key)
            model.fit(history)
            t0 = time.perf_counter()
            result = model.predict(horizon=horizon)
            elapsed = time.perf_counter() - t0

            # Build timestamps continuing from last game date (weekly cadence ~7 days apart)
            last_ts = history["timestamp"].tail(1).item()
            future_ts = [last_ts + timedelta(days=7 * (i + 1)) for i in range(horizon)]
            forecast_df = result.point.with_columns(
                pl.Series("timestamp", future_ts).alias("timestamp")
            )
        except Exception as exc:  # noqa: BLE001
            log.exception("NHL forecast failed: %s", exc)
            error = str(exc)
    else:
        if stat == "shots":
            error = (
                f"No shots data available for {team}. "
                "Shot statistics have not been ingested into the dataset yet."
            )
        else:
            error = f"No game data found for team '{team}'."

    history_chart_json = build_nhl_team_chart(history, team=team, stat=stat)
    forecast_chart_json = build_nhl_forecast_chart(history.tail(20), forecast_df, team=team, stat=stat)

    return render_template(
        "nhl/forecast.html",
        teams=teams,
        models=models,
        team=team,
        stat=stat,
        model_key=model_key,
        horizon=horizon,
        history_chart_json=history_chart_json,
        forecast_chart_json=forecast_chart_json,
        hist_stats=hist_stats,
        shots_available=shots_available,
        error=error,
    )

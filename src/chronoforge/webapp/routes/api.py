"""JSON API blueprints for ChronoForge webapp."""

from __future__ import annotations

import datetime
import logging

import polars as pl
from flask import Blueprint, current_app, jsonify, request

from chronoforge.models import get_forecaster_cached
from chronoforge.storage import duckdb_io
from chronoforge.webapp.app import get_db

log = logging.getLogger(__name__)

bp = Blueprint("api", __name__)


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------


@bp.route("/healthz")
def healthz():
    return jsonify({"status": "ok"}), 200


# ---------------------------------------------------------------------------
# Forecast
# ---------------------------------------------------------------------------


@bp.route("/forecast", methods=["POST"])
def api_forecast():
    """Run an online forecast.

    Request body (JSON)
    -------------------
    {
        "model":          "lgbm",        // registry key
        "market":         "HU",
        "horizon":        24,            // hours to predict
        "lookback_hours": 168            // training window
    }

    Response (JSON)
    ---------------
    {
        "model":       "lgbm",
        "market":      "HU",
        "predictions": [...],           // list of {timestamp, y_hat}
        "quantiles":   null | [...]     // list of {timestamp, ...}
    }
    """
    body = request.get_json(silent=True) or {}

    model_key: str = str(body.get("model", "naive"))
    market: str = str(body.get("market", current_app.config["DEFAULT_MARKET"]))
    horizon: int = int(body.get("horizon", current_app.config["DEFAULT_HORIZON"]))
    lookback: int = int(body.get("lookback_hours", current_app.config["DEFAULT_LOOKBACK_HOURS"]))

    # Validate inputs early (before expensive DB / model loads)
    if horizon < 1 or horizon > current_app.config["MAX_FORECAST_ROWS"]:
        return jsonify({"error": f"horizon must be 1–{current_app.config['MAX_FORECAST_ROWS']}"}), 400
    if lookback < 24 or lookback > 8760:
        return jsonify({"error": "lookback_hours must be 24–8760"}), 400

    try:
        model = get_forecaster_cached(model_key)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    con = get_db()
    history: pl.DataFrame = duckdb_io.fetch_history(con, market=market, lookback_hours=lookback)

    if history.is_empty():
        return jsonify({"error": f"No price history found for market={market!r}"}), 422

    try:
        model.fit(history)
        result = model.predict(horizon=horizon)
    except Exception as exc:  # noqa: BLE001
        log.exception("Forecast failed for model=%r market=%r", model_key, market)
        return jsonify({"error": f"Forecast error: {exc}"}), 500

    # Persist forecast
    run_at = datetime.datetime.now(tz=datetime.timezone.utc)
    forecast_df = result.point.with_columns([
        pl.lit(run_at).alias("run_at"),
        pl.lit(model_key).alias("model_name"),
        pl.lit(market).alias("market"),
    ])
    if result.quantiles is not None and "q_0.05" in result.quantiles.columns:
        forecast_df = forecast_df.with_columns([
            result.quantiles["q_0.05"].alias("lower_90"),
            result.quantiles["q_0.95"].alias("upper_90"),
        ])
    duckdb_io.upsert_forecasts(con, forecast_df)

    quantiles_payload = None
    if result.quantiles is not None:
        quantiles_payload = [
            {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in row.items()}
            for row in result.quantiles.to_dicts()
        ]

    predictions_payload = [
        {
            "timestamp": row["timestamp"].isoformat()
            if hasattr(row["timestamp"], "isoformat")
            else str(row["timestamp"]),
            "y_hat": row["y_hat"],
        }
        for row in result.point.to_dicts()
    ]

    return jsonify({
        "model": model_key,
        "market": market,
        "elapsed_sec": round(result.elapsed_sec, 4),
        "predictions": predictions_payload,
        "quantiles": quantiles_payload,
    })


# ---------------------------------------------------------------------------
# Models list
# ---------------------------------------------------------------------------


@bp.route("/models")
def api_models():
    """Return the list of available model keys."""
    from chronoforge.models import MODEL_DISPLAY_NAMES, list_model_names  # noqa: PLC0415

    return jsonify([
        {"key": k, "label": MODEL_DISPLAY_NAMES.get(k, k)}
        for k in list_model_names()
    ])

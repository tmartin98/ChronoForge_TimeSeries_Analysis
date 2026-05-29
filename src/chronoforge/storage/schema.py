"""DuckDB DDL for all ChronoForge tables.

All timestamps are stored as TIMESTAMPTZ (UTC).
Composite primary keys enforce idempotent upsert logic.
"""

from __future__ import annotations

PRICES_DDL = """
CREATE TABLE IF NOT EXISTS prices (
    timestamp      TIMESTAMPTZ NOT NULL,
    market         VARCHAR     NOT NULL,
    price_eur_mwh  DOUBLE      NOT NULL,
    ingested_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (timestamp, market)
)
"""

WEATHER_HOURLY_DDL = """
CREATE TABLE IF NOT EXISTS weather_hourly (
    timestamp           TIMESTAMPTZ NOT NULL,
    location            VARCHAR     NOT NULL,
    latitude            DOUBLE,
    longitude           DOUBLE,
    temperature_2m      DOUBLE,
    wind_speed_10m      DOUBLE,
    shortwave_radiation DOUBLE,
    cloud_cover         DOUBLE,
    ingested_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (timestamp, location)
)
"""

NHL_GAMES_DDL = """
CREATE TABLE IF NOT EXISTS nhl_games (
    game_id     BIGINT  NOT NULL PRIMARY KEY,
    game_date   DATE    NOT NULL,
    season      VARCHAR NOT NULL,
    home_team   VARCHAR NOT NULL,
    away_team   VARCHAR NOT NULL,
    home_score  INTEGER,
    away_score  INTEGER,
    home_shots  INTEGER,
    away_shots  INTEGER,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
)
"""

FORECASTS_DDL = """
CREATE TABLE IF NOT EXISTS forecasts (
    run_at       TIMESTAMPTZ NOT NULL,
    model_name   VARCHAR     NOT NULL,
    market       VARCHAR     NOT NULL,
    timestamp    TIMESTAMPTZ NOT NULL,
    y_hat        DOUBLE      NOT NULL,
    lower_90     DOUBLE,
    upper_90     DOUBLE,
    PRIMARY KEY (run_at, model_name, market, timestamp)
)
"""

MODEL_METRICS_DDL = """
CREATE TABLE IF NOT EXISTS model_metrics (
    model_name   VARCHAR NOT NULL,
    market       VARCHAR NOT NULL,
    eval_date    DATE    NOT NULL,
    mase         DOUBLE,
    smape        DOUBLE,
    cov90        DOUBLE,
    p95_lat_ms   DOUBLE,
    PRIMARY KEY (model_name, market, eval_date)
)
"""

ALL_DDL: list[str] = [
    PRICES_DDL,
    WEATHER_HOURLY_DDL,
    NHL_GAMES_DDL,
    FORECASTS_DDL,
    MODEL_METRICS_DDL,
]

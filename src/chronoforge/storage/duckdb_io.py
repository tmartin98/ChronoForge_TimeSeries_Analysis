"""DuckDB I/O helpers — idempotent upsert, query utilities.

All public functions accept a DuckDBPyConnection so they're easy to
test with an in-memory database (:memory:).

Usage example
-------------
    import duckdb
    from chronoforge.storage.duckdb_io import ensure_schema, upsert_prices

    con = duckdb.connect("data/curated/chronoforge.duckdb")
    ensure_schema(con)
    upsert_prices(con, df)
"""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import polars as pl

from chronoforge.storage.schema import ALL_DDL

log = logging.getLogger(__name__)

_DEFAULT_DB = Path("data/curated/chronoforge.duckdb")


def connect(path: Path | str | None = None) -> duckdb.DuckDBPyConnection:
    """Open (or create) a DuckDB file database and return the connection.

    Pass None or ":memory:" for an in-memory database (useful for tests).
    """
    db_path = str(path) if path is not None else str(_DEFAULT_DB)
    if db_path != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(db_path)


def ensure_schema(con: duckdb.DuckDBPyConnection) -> None:
    """Create all tables if they don't exist yet (idempotent)."""
    for ddl in ALL_DDL:
        con.execute(ddl)
    log.debug("Schema ensured.")


def upsert_prices(con: duckdb.DuckDBPyConnection, df: pl.DataFrame) -> int:
    """Upsert electricity price rows into the prices table.

    Existing rows with the same (timestamp, market) are updated.
    Returns the number of rows written.

    Parameters
    ----------
    con:
        Open DuckDB connection (schema must already exist).
    df:
        Polars DataFrame with at minimum: timestamp, market, price_eur_mwh.
    """
    if df.is_empty():
        return 0

    # Add ingested_at if missing
    if "ingested_at" not in df.columns:
        import datetime
        df = df.with_columns(
            pl.lit(datetime.datetime.now(tz=datetime.timezone.utc)).alias("ingested_at")
        )

    con.register("_staging_prices", df.to_arrow())
    con.execute("""
        INSERT INTO prices (timestamp, market, price_eur_mwh, ingested_at)
        SELECT timestamp, market, price_eur_mwh, ingested_at
        FROM _staging_prices
        ON CONFLICT (timestamp, market) DO UPDATE
            SET price_eur_mwh = excluded.price_eur_mwh,
                ingested_at   = excluded.ingested_at
    """)
    con.unregister("_staging_prices")
    n = len(df)
    log.info("Upserted %d price rows.", n)
    return n


def upsert_weather(con: duckdb.DuckDBPyConnection, df: pl.DataFrame) -> int:
    """Upsert weather rows into the weather_hourly table."""
    if df.is_empty():
        return 0

    if "ingested_at" not in df.columns:
        import datetime
        df = df.with_columns(
            pl.lit(datetime.datetime.now(tz=datetime.timezone.utc)).alias("ingested_at")
        )

    con.register("_staging_weather", df.to_arrow())
    con.execute("""
        INSERT INTO weather_hourly
            (timestamp, location, latitude, longitude,
             temperature_2m, wind_speed_10m, shortwave_radiation, cloud_cover, ingested_at)
        SELECT timestamp, location, latitude, longitude,
               temperature_2m, wind_speed_10m, shortwave_radiation, cloud_cover, ingested_at
        FROM _staging_weather
        ON CONFLICT (timestamp, location) DO UPDATE
            SET temperature_2m      = excluded.temperature_2m,
                wind_speed_10m      = excluded.wind_speed_10m,
                shortwave_radiation = excluded.shortwave_radiation,
                cloud_cover         = excluded.cloud_cover,
                ingested_at         = excluded.ingested_at
    """)
    con.unregister("_staging_weather")
    n = len(df)
    log.info("Upserted %d weather rows.", n)
    return n


def upsert_nhl_games(con: duckdb.DuckDBPyConnection, df: pl.DataFrame) -> int:
    """Upsert NHL game rows into the nhl_games table."""
    if df.is_empty():
        return 0

    if "ingested_at" not in df.columns:
        import datetime
        df = df.with_columns(
            pl.lit(datetime.datetime.now(tz=datetime.timezone.utc)).alias("ingested_at")
        )

    con.register("_staging_nhl", df.to_arrow())
    con.execute("""
        INSERT INTO nhl_games
        SELECT * FROM _staging_nhl
        ON CONFLICT (game_id) DO UPDATE
            SET home_score  = excluded.home_score,
                away_score  = excluded.away_score,
                home_shots  = excluded.home_shots,
                away_shots  = excluded.away_shots,
                ingested_at = excluded.ingested_at
    """)
    con.unregister("_staging_nhl")
    n = len(df)
    log.info("Upserted %d NHL game rows.", n)
    return n


def query(con: duckdb.DuckDBPyConnection, sql: str) -> pl.DataFrame:
    """Execute a SELECT and return results as a Polars DataFrame."""
    return con.execute(sql).pl()


def query_p(
    con: duckdb.DuckDBPyConnection,
    sql: str,
    params: list,
) -> pl.DataFrame:
    """Execute a parameterised SELECT (? placeholders) and return as Polars."""
    return con.execute(sql, params).pl()


# ---------------------------------------------------------------------------
# Webapp-specific query helpers
# ---------------------------------------------------------------------------


def upsert_forecasts(con: duckdb.DuckDBPyConnection, df: pl.DataFrame) -> int:
    """Upsert forecast rows (run_at, model_name, market, timestamp PK).

    Parameters
    ----------
    df:
        Polars DataFrame with columns: run_at, model_name, market,
        timestamp, y_hat, and optionally lower_90, upper_90.
    """
    if df.is_empty():
        return 0
    if "lower_90" not in df.columns:
        df = df.with_columns(pl.lit(None).cast(pl.Float64).alias("lower_90"))
    if "upper_90" not in df.columns:
        df = df.with_columns(pl.lit(None).cast(pl.Float64).alias("upper_90"))
    con.register("_staging_forecasts", df.to_arrow())
    con.execute("""
        INSERT INTO forecasts
        SELECT run_at, model_name, market, timestamp, y_hat, lower_90, upper_90
        FROM _staging_forecasts
        ON CONFLICT (run_at, model_name, market, timestamp) DO UPDATE
            SET y_hat    = excluded.y_hat,
                lower_90 = excluded.lower_90,
                upper_90 = excluded.upper_90
    """)
    con.unregister("_staging_forecasts")
    n = len(df)
    log.info("Upserted %d forecast rows.", n)
    return n


def upsert_model_metrics(con: duckdb.DuckDBPyConnection, df: pl.DataFrame) -> int:
    """Upsert model evaluation metrics.

    Parameters
    ----------
    df:
        Polars DataFrame with columns: model_name, market, eval_date,
        and optionally mase, smape, cov90, p95_lat_ms.
    """
    if df.is_empty():
        return 0
    for col in ("mase", "smape", "cov90", "p95_lat_ms"):
        if col not in df.columns:
            df = df.with_columns(pl.lit(None).cast(pl.Float64).alias(col))
    con.register("_staging_metrics", df.to_arrow())
    con.execute("""
        INSERT INTO model_metrics
        SELECT model_name, market, eval_date, mase, smape, cov90, p95_lat_ms
        FROM _staging_metrics
        ON CONFLICT (model_name, market, eval_date) DO UPDATE
            SET mase       = excluded.mase,
                smape      = excluded.smape,
                cov90      = excluded.cov90,
                p95_lat_ms = excluded.p95_lat_ms
    """)
    con.unregister("_staging_metrics")
    n = len(df)
    log.info("Upserted %d model-metric rows.", n)
    return n


def latest_forecast(
    con: duckdb.DuckDBPyConnection,
    market: str = "HU",
    model_name: str | None = None,
) -> pl.DataFrame:
    """Return the most recent forecast run for a market, joined with actuals.

    Returns a Polars DataFrame with columns:
    ``ts``, ``actual`` (nullable), ``y_hat``, ``lower_90``, ``upper_90``,
    ``model_name``.
    """
    where_model = "AND f.model_name = ?" if model_name else ""
    params: list = [market, market]
    if model_name:
        params.append(model_name)
    sql = f"""
        SELECT
            f.timestamp  AS ts,
            p.price_eur_mwh AS actual,
            f.y_hat,
            f.lower_90,
            f.upper_90,
            f.model_name
        FROM forecasts f
        LEFT JOIN prices p
            ON p.timestamp = f.timestamp AND p.market = f.market
        WHERE f.market = ?
          AND f.run_at = (
              SELECT MAX(run_at) FROM forecasts WHERE market = ?
          )
          {where_model}
        ORDER BY f.timestamp
    """
    return query_p(con, sql, params)


def leaderboard(
    con: duckdb.DuckDBPyConnection,
    market: str | None = None,
    window_days: int = 7,
) -> pl.DataFrame:
    """Aggregate model metrics over the last ``window_days`` days.

    Returns columns: ``model``, ``mase``, ``smape``, ``cov90``, ``p95_ms``.
    """
    where_market = "AND market = ?" if market else ""
    params: list[object] = [window_days]
    if market:
        params.append(market)
    sql = f"""
        SELECT
            model_name           AS model,
            AVG(mase)            AS mase,
            AVG(smape)           AS smape,
            AVG(cov90)           AS cov90,
            AVG(p95_lat_ms)      AS p95_ms
        FROM model_metrics
        WHERE eval_date >= CURRENT_DATE - INTERVAL (?) DAY
          {where_market}
        GROUP BY model_name
        ORDER BY mase ASC NULLS LAST
    """
    return query_p(con, sql, params)


def list_markets(con: duckdb.DuckDBPyConnection) -> list[str]:
    """Return distinct market codes from the prices table."""
    df = query(con, "SELECT DISTINCT market FROM prices ORDER BY market")
    if df.is_empty():
        return ["HU", "DE", "AT"]  # sensible fallback
    return df["market"].to_list()


def fetch_history(
    con: duckdb.DuckDBPyConnection,
    market: str,
    lookback_hours: int = 168,
) -> pl.DataFrame:
    """Return the last ``lookback_hours`` hours of prices for a market.

    Returns columns: ``timestamp``, ``y`` (price_eur_mwh).
    """
    return query_p(
        con,
        """
        SELECT timestamp, price_eur_mwh AS y
        FROM prices
        WHERE market = ?
          AND timestamp >= NOW() - INTERVAL (?) HOUR
        ORDER BY timestamp ASC
        """,
        [market, lookback_hours],
    )


# ---------------------------------------------------------------------------
# NHL helpers
# ---------------------------------------------------------------------------


def list_teams(con: duckdb.DuckDBPyConnection) -> list[str]:
    """Return distinct team abbreviations present in nhl_games."""
    df = con.execute("""
        SELECT DISTINCT home_team AS team FROM nhl_games
        UNION
        SELECT DISTINCT away_team FROM nhl_games
        ORDER BY 1
    """).pl()
    if df.is_empty():
        return ["BOS", "EDM", "FLA", "MTL", "NYR", "TOR"]
    return df["team"].to_list()


def nhl_standings(
    con: duckdb.DuckDBPyConnection,
    season: str = "20242025",
) -> pl.DataFrame:
    """Win/loss standings for a season, sorted by wins DESC."""
    return con.execute("""
        SELECT
            team,
            COUNT(*)                                              AS gp,
            SUM(CASE WHEN gf > ga THEN 1 ELSE 0 END)             AS wins,
            SUM(CASE WHEN gf < ga THEN 1 ELSE 0 END)             AS losses,
            SUM(gf)                                               AS goals_for,
            SUM(ga)                                               AS goals_against,
            ROUND(SUM(gf)::DOUBLE / NULLIF(COUNT(*), 0), 2)      AS gpg
        FROM (
            SELECT home_team AS team, home_score AS gf, away_score AS ga
            FROM nhl_games WHERE season = ?
            UNION ALL
            SELECT away_team, away_score, home_score
            FROM nhl_games WHERE season = ?
        )
        GROUP BY team
        ORDER BY wins DESC, goals_for DESC
    """, [season, season]).pl()


def nhl_recent_games(
    con: duckdb.DuckDBPyConnection,
    team: str | None = None,
    limit: int = 20,
) -> pl.DataFrame:
    """Most recent NHL games, optionally filtered by team."""
    if team:
        return con.execute("""
            SELECT game_date, home_team, away_team, home_score, away_score,
                   home_shots, away_shots, season
            FROM nhl_games
            WHERE home_team = ? OR away_team = ?
            ORDER BY game_date DESC
            LIMIT ?
        """, [team, team, limit]).pl()
    return con.execute("""
        SELECT game_date, home_team, away_team, home_score, away_score,
               home_shots, away_shots, season
        FROM nhl_games
        ORDER BY game_date DESC
        LIMIT ?
    """, [limit]).pl()


def fetch_nhl_team_history(
    con: duckdb.DuckDBPyConnection,
    team: str,
    stat: str = "goals",
) -> pl.DataFrame:
    """Per-game stats for one team as a forecast-ready time series.

    Returns a DataFrame with columns ``timestamp`` (UTC) and ``y`` (float).
    """
    if stat == "shots":
        val_expr = (
            "CASE WHEN home_team = ? "
            "THEN CAST(home_shots AS DOUBLE) "
            "ELSE CAST(away_shots AS DOUBLE) END"
        )
        # Only require the relevant team's shot column to be non-null
        null_filter = (
            "AND ((home_team = ? AND home_shots IS NOT NULL)"
            "  OR (away_team = ? AND away_shots IS NOT NULL))"
        )
        params = [team, team, team, team, team]
    else:
        val_expr = (
            "CASE WHEN home_team = ? "
            "THEN CAST(home_score AS DOUBLE) "
            "ELSE CAST(away_score AS DOUBLE) END"
        )
        null_filter = "AND home_score IS NOT NULL"
        params = [team, team, team]
    return con.execute(f"""
        SELECT
            CAST(game_date AS TIMESTAMPTZ) AS timestamp,
            {val_expr}                     AS y
        FROM nhl_games
        WHERE (home_team = ? OR away_team = ?)
          {null_filter}
        ORDER BY game_date ASC
    """, params).pl()




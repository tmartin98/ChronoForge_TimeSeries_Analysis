"""Flask app factory for ChronoForge webapp."""

from __future__ import annotations

import logging

import duckdb
from flask import Flask, g

from chronoforge.storage.duckdb_io import ensure_schema

log = logging.getLogger(__name__)


def create_app(config: object | str | None = None) -> Flask:
    """Create and configure the Flask application.

    Parameters
    ----------
    config:
        A config object, dotted import string, or ``None`` to use the
        ``Default`` config.  Pass ``"chronoforge.webapp.config.Testing"``
        in tests.

    Returns
    -------
    Flask
        Fully-configured application instance.
    """
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )

    # ------------------------------------------------------------------ #
    # Configuration
    # ------------------------------------------------------------------ #
    if config is None:
        app.config.from_object("chronoforge.webapp.config.Default")
    elif isinstance(config, str):
        app.config.from_object(config)
    else:
        app.config.from_object(config)

    # ------------------------------------------------------------------ #
    # Database teardown
    # ------------------------------------------------------------------ #
    app.teardown_appcontext(_close_db)

    # ------------------------------------------------------------------ #
    # Blueprints
    # ------------------------------------------------------------------ #
    from chronoforge.webapp.routes.views import bp as views_bp  # noqa: PLC0415
    from chronoforge.webapp.routes.api import bp as api_bp  # noqa: PLC0415
    from chronoforge.webapp.routes.nhl_views import bp as nhl_bp  # noqa: PLC0415

    app.register_blueprint(views_bp)
    app.register_blueprint(api_bp, url_prefix="/api")
    app.register_blueprint(nhl_bp, url_prefix="/nhl")

    log.info("ChronoForge webapp created (db=%s).", app.config.get("DUCKDB_PATH"))
    return app


# ---------------------------------------------------------------------------
# Per-request DuckDB connection
# ---------------------------------------------------------------------------


def get_db() -> duckdb.DuckDBPyConnection:
    """Return the per-request DuckDB connection (created on first call).

    In test mode (``DUCKDB_PATH=":memory:"``) a fresh in-memory DB is created
    per request so tests remain isolated.
    """
    from flask import current_app  # noqa: PLC0415

    if "db" not in g:
        path: str = current_app.config["DUCKDB_PATH"]
        g.db = duckdb.connect(path)
        ensure_schema(g.db)
    return g.db  # type: ignore[return-value]


def _close_db(exc: BaseException | None = None) -> None:  # noqa: ARG001
    db: duckdb.DuckDBPyConnection | None = g.pop("db", None)
    if db is not None:
        db.close()

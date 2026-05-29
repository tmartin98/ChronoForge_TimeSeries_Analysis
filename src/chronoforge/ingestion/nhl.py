"""NHL Stats API client.

Uses the undocumented but publicly accessible NHL API at api-web.nhle.com.
No authentication required.

⚠️  The NHL API is unofficial and may break without notice.
    If endpoints change, update _BASE_URL and the parsing functions here.
    Always pin the version of any NHL wrapper library used.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

import httpx
import polars as pl

from chronoforge.ingestion.schemas import NHLGameRow

log = logging.getLogger(__name__)

_BASE_URL = "https://api-web.nhle.com/v1"
_TIMEOUT = 30.0

# NHL 3-letter → full name mapping for reference (not used in parsing)
GAME_TYPE_REGULAR = 2
GAME_TYPE_PLAYOFFS = 3


async def _get(url: str, params: dict[str, Any] | None = None) -> Any:
    """Thin async GET helper with error logging."""
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        r = await client.get(url, params=params)
        r.raise_for_status()
        return r.json()


async def fetch_season_schedule(season: str) -> list[int]:
    """Return all regular-season game IDs for a given season string.

    Parameters
    ----------
    season:
        NHL season string, e.g. "20232024".

    Returns
    -------
    List of integer game IDs.
    """
    url = f"{_BASE_URL}/schedule/calendar/{season}"
    log.info("Fetching NHL schedule for season %s", season)
    data = await _get(url)
    game_ids: list[int] = []
    for week in data.get("gameWeek", []):
        for game in week.get("games", []):
            if game.get("gameType") == GAME_TYPE_REGULAR:
                game_ids.append(int(game["id"]))
    return game_ids


async def fetch_game_boxscore(game_id: int) -> dict[str, Any]:
    """Fetch full boxscore for a single game.

    Returns the raw API response dict. Use parse_game_row() to extract
    the canonical NHLGameRow.
    """
    url = f"{_BASE_URL}/gamecenter/{game_id}/boxscore"
    log.debug("Fetching boxscore for game_id=%d", game_id)
    return await _get(url)  # type: ignore[return-value]


def parse_game_row(data: dict[str, Any]) -> NHLGameRow:
    """Extract NHLGameRow from a boxscore API response.

    Parameters
    ----------
    data:
        Raw dict returned by fetch_game_boxscore().
    """
    home: dict[str, Any] = data.get("homeTeam", {})
    away: dict[str, Any] = data.get("awayTeam", {})

    raw_date = data.get("gameDate", "1900-01-01")
    # NHL API returns ISO date strings like "2024-01-10"
    try:
        game_date = datetime.fromisoformat(raw_date)
    except ValueError:
        game_date = datetime(1900, 1, 1)

    return NHLGameRow(
        game_id=int(data["id"]),
        game_date=game_date,
        season=str(data.get("season", "")),
        home_team=str(home.get("abbrev", "")),
        away_team=str(away.get("abbrev", "")),
        home_score=int(home.get("score", 0)),
        away_score=int(away.get("score", 0)),
        home_shots=home.get("sog"),
        away_shots=away.get("sog"),
    )


async def fetch_team_season(
    team_abbr: str,
    season: str,
) -> pl.DataFrame:
    """Fetch all regular-season games for a team in one API call.

    Parameters
    ----------
    team_abbr:
        NHL 3-letter abbreviation, e.g. "TOR", "MTL".
    season:
        Season string, e.g. "20232024".

    Returns
    -------
    Polars DataFrame with one row per game. Returns empty DataFrame (with
    correct schema) if no games found.
    """
    url = f"{_BASE_URL}/club-schedule-season/{team_abbr}/{season}"
    log.info("Fetching NHL team schedule: %s %s", team_abbr, season)
    data = await _get(url)

    rows: list[dict[str, Any]] = []
    for g in data.get("games", []):
        if g.get("gameType") != GAME_TYPE_REGULAR:
            continue
        home: dict[str, Any] = g.get("homeTeam", {})
        away: dict[str, Any] = g.get("awayTeam", {})
        rows.append({
            "game_id": int(g["id"]),
            "game_date": str(g.get("gameDate", "")),
            "season": season,
            "home_team": str(home.get("abbrev", "")),
            "away_team": str(away.get("abbrev", "")),
            "home_score": int(home.get("score", 0)),
            "away_score": int(away.get("score", 0)),
            "home_shots": home.get("sog"),
            "away_shots": away.get("sog"),
        })

    _schema: dict[str, type[pl.DataType]] = {
        "game_id": pl.Int64,
        "game_date": pl.String,
        "season": pl.String,
        "home_team": pl.String,
        "away_team": pl.String,
        "home_score": pl.Int32,
        "away_score": pl.Int32,
        "home_shots": pl.Int32,
        "away_shots": pl.Int32,
    }
    if not rows:
        return pl.DataFrame(schema=_schema)

    return pl.DataFrame(rows).cast(  # type: ignore[arg-type]
        {
            "game_id": pl.Int64,
            "home_score": pl.Int32,
            "away_score": pl.Int32,
        }
    )

"""Step 3: live sports-scores layer for TRUE in-play context.

Kalshi's ``close_time`` is padded and unreliable for detecting whether a game is
actually live, so a model reasoning only from Kalshi data cannot tell "pregame"
from "bottom of the 9th, down 1". This module attaches the real game state
(score, period/inning, status) from ESPN's public scoreboard JSON - free, no key
- so the brain can spot a market price that lags the live situation.

It is best-effort: any parse/network failure yields no line (the brain simply
gets momentum + news only). Scoreboards are cached per league for a few seconds
so a full scan hits each league's endpoint at most once.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import TYPE_CHECKING

try:
    import httpx
except ImportError:  # pragma: no cover - httpx ships with pykalshi
    httpx = None  # type: ignore

from config import Config

if TYPE_CHECKING:
    from scanner import Candidate

logger = logging.getLogger("trader.scores")

ESPN = "https://site.api.espn.com/apis/site/v2/sports/{path}/scoreboard"

# Kalshi series-prefix token -> (display league, ESPN sport path).
# Order matters: check the more specific tokens first (WNBA before NBA, etc.).
LEAGUES: list[tuple[str, str, str]] = [
    ("WNBA", "WNBA", "basketball/wnba"),
    ("NCAAF", "NCAAF", "football/college-football"),
    ("CFB", "NCAAF", "football/college-football"),
    ("NCAAB", "NCAAB", "basketball/mens-college-basketball"),
    ("MLB", "MLB", "baseball/mlb"),
    ("NBA", "NBA", "basketball/nba"),
    ("NFL", "NFL", "football/nfl"),
    ("NHL", "NHL", "hockey/nhl"),
    ("MLS", "MLS", "soccer/usa.1"),
    ("EPL", "EPL", "soccer/eng.1"),
    ("UCL", "UCL", "soccer/uefa.champions"),
]

# strips a leading Kalshi date stamp like "26JUL011310" -> "" leaving team codes
_DATE_RE = re.compile(r"^\d{2}[A-Z]{3}\d+")
# captures the date stamp: YY MON DD (+ optional HHMM), e.g. "26JUL061410"
_DATE_PARSE_RE = re.compile(r"^(\d{2})([A-Z]{3})(\d{2})")
_MONTHS = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}


def parse_game_date(ticker: str) -> str | None:
    """Return the game's calendar date as 'YYYYMMDD' from the ticker, or None.

    e.g. 'KXMLBGAME-26JUL061410PHIKC-PHI' -> '20260706'. This is essential:
    matching by teams alone would confuse the same matchup on different days
    (e.g. a series), making the bot think a future game already finished.
    """
    parts = ticker.split("-")
    if len(parts) < 2:
        return None
    m = _DATE_PARSE_RE.match(parts[1].strip().upper())
    if not m:
        return None
    yy, mon, dd = m.group(1), m.group(2), m.group(3)
    month = _MONTHS.get(mon)
    if month is None:
        return None
    return f"20{yy}{month:02d}{int(dd):02d}"


def league_of(ticker: str) -> tuple[str, str] | None:
    """Return (display_league, espn_path) for a market ticker, or None."""
    prefix = ticker.split("-", 1)[0].upper()
    for token, display, path in LEAGUES:
        if token in prefix:
            return display, path
    return None


def parse_matchup(ticker: str) -> tuple[str, str] | None:
    """Extract (yes_team, opponent) team codes from a game ticker.

    e.g. 'KXMLBGAME-26JUL011310TEXCLE-TEX' -> ('TEX', 'CLE').
    Returns None for non-team markets (totals, props: 'KXMLBTOTAL-...-11').
    """
    parts = ticker.split("-")
    if len(parts) < 3:
        return None
    yes = parts[-1].strip().upper()
    if not yes.isalpha() or not (2 <= len(yes) <= 4):
        return None
    teams = _DATE_RE.sub("", parts[1].strip().upper())
    opp = teams.replace(yes, "", 1) if yes in teams else teams
    return yes, opp or "?"


def _team_matches(code: str, abbr: str) -> bool:
    if not code or not abbr:
        return False
    a, b = code.upper(), abbr.upper()
    return a == b or a in b or b in a


class ScoresProvider:
    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg
        self._cache: dict[str, tuple[float, list[dict]]] = {}   # path -> (ts, events)
        self._locks: dict[str, asyncio.Lock] = {}
        self._client: "httpx.AsyncClient | None" = None

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def line(self, cand: "Candidate") -> str | None:
        """Return a one-line live-game summary for a sports candidate, or None."""
        if not self._cfg.use_scores or httpx is None:
            return None
        if cand.domain != "sports":
            return None
        lg = league_of(cand.ticker)
        matchup = parse_matchup(cand.ticker)
        if lg is None or matchup is None:
            return None
        display, path = lg
        yes_team, opp = matchup
        game_date = parse_game_date(cand.ticker)
        if game_date is None:
            return None  # can't verify the date -> don't risk a wrong-game match
        try:
            events = await self._scoreboard(path, game_date)
        except Exception as exc:  # noqa: BLE001 - best-effort
            logger.debug("scores fetch failed (%s %s): %s", path, game_date, exc)
            return None
        comp = self._find(events, yes_team, opp)
        if comp is None:
            return None
        return self._format(display, comp, yes_team)

    async def _scoreboard(self, path: str, date: str) -> list[dict]:
        """Fetch the scoreboard for a specific YYYYMMDD so we only ever match
        the game on the ticker's actual date (never a same-teams game on another
        day). Cached per (league, date)."""
        key = f"{path}:{date}"
        now = time.time()
        cached = self._cache.get(key)
        if cached and now - cached[0] < self._cfg.scores_ttl_s:
            return cached[1]
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            cached = self._cache.get(key)
            if cached and time.time() - cached[0] < self._cfg.scores_ttl_s:
                return cached[1]
            if self._client is None:
                self._client = httpx.AsyncClient(
                    timeout=self._cfg.scores_timeout_s,
                    headers={"User-Agent": "kalshi-underdog-bot/1.0"},
                )
            resp = await self._client.get(ESPN.format(path=path), params={"dates": date})
            resp.raise_for_status()
            events = resp.json().get("events", []) or []
            self._cache[key] = (time.time(), events)
            return events

    @staticmethod
    def _find(events: list[dict], yes_team: str, opp: str) -> dict | None:
        for ev in events:
            comps = ev.get("competitions") or []
            if not comps:
                continue
            comp = comps[0]
            abbrs = [
                (c.get("team") or {}).get("abbreviation", "")
                for c in comp.get("competitors", [])
            ]
            yes_hit = any(_team_matches(yes_team, a) for a in abbrs)
            opp_hit = opp in ("?", "") or any(_team_matches(opp, a) for a in abbrs)
            if yes_hit and opp_hit:
                return comp
        return None

    @staticmethod
    def _format(display: str, comp: dict, yes_team: str) -> str | None:
        status = (comp.get("status") or {}).get("type") or {}
        state = status.get("state")           # pre | in | post
        detail = status.get("detail") or status.get("description") or ""
        competitors = comp.get("competitors") or []
        if len(competitors) != 2:
            return None

        def side(c: dict) -> dict:
            team = c.get("team") or {}
            return {
                "abbr": team.get("abbreviation", "?"),
                "name": team.get("shortDisplayName") or team.get("displayName") or "?",
                "score": c.get("score", "?"),
                "home": c.get("homeAway") == "home",
            }

        a, b = side(competitors[0]), side(competitors[1])
        yes_c = a if _team_matches(yes_team, a["abbr"]) else b
        opp_c = b if yes_c is a else a
        loc = "home" if yes_c["home"] else "away"

        if state == "pre":
            return (
                f"LIVE SCORES ({display}): {a['abbr']} @ {b['abbr']} has NOT started "
                f"(pregame, {detail}). Market YES = {yes_c['abbr']} ({loc})."
            )
        if state == "post":
            won = _num(yes_c["score"]) > _num(opp_c["score"])
            return (
                f"LIVE SCORES ({display}): FINAL {a['abbr']} {a['score']} - "
                f"{b['abbr']} {b['score']}. Market YES = {yes_c['abbr']} "
                f"{'WON' if won else 'LOST'}."
            )
        # in-progress
        ys, os_ = _num(yes_c["score"]), _num(opp_c["score"])
        if ys > os_:
            standing = f"LEADING by {ys - os_}"
        elif ys < os_:
            standing = f"TRAILING by {os_ - ys}"
        else:
            standing = "TIED"
        return (
            f"LIVE SCORES ({display}) IN PROGRESS: {a['abbr']} {a['score']} - "
            f"{b['abbr']} {b['score']} ({detail}). Market YES = {yes_c['abbr']} "
            f"({loc}), currently {standing}."
        )


def _num(x) -> int:
    try:
        return int(x)
    except (TypeError, ValueError):
        return 0

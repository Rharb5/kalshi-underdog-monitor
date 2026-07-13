"""Central configuration for the LLM-brain trading system.

Everything is overridable via environment variables (a local .env is loaded by
the entrypoint). Trading is OFF by default and, when enabled, runs in DRY-RUN
until LIVE_TRADING=true. Nothing is ever sent without passing the confirm gate.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

logger = logging.getLogger("trader.config")


# --------------------------------------------------------------------------- #
# Domain <-> Kalshi category mapping (grounded against the live series list)
# --------------------------------------------------------------------------- #
DOMAIN_CATEGORIES: dict[str, set[str]] = {
    "sports": {"sports"},
    "politics": {"politics", "elections", "world"},
    "economics": {"economics", "financials"},
}

# Categories we never trade regardless of domain selection.
BANNED_CATEGORIES: set[str] = {"exotics", "mentions"}


def category_to_domain(category: str | None, enabled: tuple[str, ...]) -> str | None:
    """Map a Kalshi series category to one of our enabled domains, else None."""
    if not category:
        return None
    c = category.strip().lower()
    if c in BANNED_CATEGORIES:
        return None
    for domain in enabled:
        if c in DOMAIN_CATEGORIES.get(domain, set()):
            return domain
    return None


# --------------------------------------------------------------------------- #
# Env helpers
# --------------------------------------------------------------------------- #
def _dec(name: str, default: Decimal) -> Decimal:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return Decimal(raw)
    except (InvalidOperation, ValueError):
        logger.warning("Invalid %s=%r; using default %s", name, raw, default)
        return default


def _float(name: str, default: float) -> float:
    return float(_dec(name, Decimal(str(default))))


def _int(name: str, default: int) -> int:
    return int(_dec(name, Decimal(default)))


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _csv(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return tuple(x.strip().lower() for x in raw.split(",") if x.strip())


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Config:
    # -- Kalshi env --
    use_demo: bool = False
    log_level: str = "INFO"

    # -- Domains & scan cadence --
    domains: tuple[str, ...] = ("sports", "politics", "economics")
    scan_interval_s: float = 60.0
    max_candidates_per_scan: int = 6          # cap LLM calls (cost control)
    max_cycles: int = 0                       # 0 = run forever; >0 stops after N scans

    # -- Structural (pre-brain) filters --
    # NOTE: close_time is padded by Kalshi (a game today can show a close a few
    # days out), so the window is generous; true in-play needs the scores layer.
    max_hours_to_close: float = 96.0          # near-term window
    min_volume_24h: Decimal = Decimal("1000") # contracts traded last 24h
    min_open_interest: Decimal = Decimal("500")
    # liquidity_dollars is NOT populated on the list endpoint (always 0), so we
    # rely on volume_24h + open_interest + two-sided book + spread instead.
    min_liquidity_dollars: Decimal = Decimal("0")
    max_spread: Decimal = Decimal("0.05")     # yes_ask - yes_bid ceiling
    min_price: Decimal = Decimal("0.05")      # avoid ~resolved markets
    max_price: Decimal = Decimal("0.95")

    # -- Market-type quality gate (learned from settled P&L) --
    # Yesterday the profit came entirely from game/match WINNER markets, while
    # sports derivative/prop markets (run totals, spreads, first-5-innings,
    # run-first-inning, home-run) and thin leagues (NPB) were net losers. Skip
    # those series so the budget only backs markets where the brain has an edge.
    deny_series_keywords: tuple[str, ...] = (
        "TOTAL", "SPREAD", "TEAMTOTAL", "F5", "RFI", "HR", "MARGIN",
    )
    deny_series_prefixes: tuple[str, ...] = ("KXNPB", "KXKBO")
    # ALLOWLIST (sports only): the brain only has a reliable edge on game/match
    # WINNER markets (yesterday's sole profit source), NOT on props/derivatives
    # (player strikeouts, outs, home runs, starting lineups, run totals, index
    # levels). Kalshi winner series end in GAME/MATCH; everything else is denied.
    allow_series_suffixes: tuple[str, ...] = ("GAME", "MATCH")
    # One position per underlying event/game: prevents correlated stacking and
    # opposite-side self-sabotage on the same game.
    one_trade_per_event: bool = True

    # -- Live context (Kalshi price/volume momentum; no external key) --
    use_price_context: bool = True
    momentum_window_min: int = 30             # lookback for recent trade flow

    # -- Brain (OpenAI) --
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    min_confidence: float = 0.60              # brain confidence floor
    min_edge: Decimal = Decimal("0.05")       # required |fair - price| edge

    # -- Confirmation --
    confirm_mode: str = "terminal"            # terminal | auto | telegram

    # -- Trading master switches --
    enable_trading: bool = False
    live_trading: bool = False

    # -- Risk caps --
    max_stake_per_trade: Decimal = Decimal("2.00")
    max_total_spend: Decimal = Decimal("10.00")
    # Cap total spend on any single underlying event/game so the bot can't stack
    # many correlated bets (game winner + spread + totals) on one matchup.
    max_per_event_spend: Decimal = Decimal("4.00")
    max_entry_price: Decimal = Decimal("0.95")   # two-way: allow favorites too
    min_balance: Decimal = Decimal("1.00")
    payout: Decimal = Decimal("1.00")

    # -- News layer (Step 2: OpenAI web-search catalysts) --
    use_news: bool = False                    # pull real headlines for the brain
    news_domains: tuple[str, ...] = ("politics", "economics")  # where news adds edge
    news_model: str = "gpt-4o-mini"           # must support the web_search tool
    news_tool: str = "web_search"             # "web_search" | "web_search_preview"
    news_ttl_min: int = 20                    # cache a search per event this long
    news_timeout_s: float = 25.0

    # -- Live scores layer (Step 3: ESPN scoreboard for true in-play) --
    use_scores: bool = True                   # attach live game state to sports mkts
    scores_ttl_s: int = 25                    # cache a league scoreboard this long
    scores_timeout_s: float = 8.0

    @classmethod
    def from_env(cls) -> "Config":
        return cls(
            use_demo=_bool("KALSHI_DEMO", cls.use_demo),
            log_level=os.getenv("LOG_LEVEL", cls.log_level).upper(),
            domains=_csv("TRADE_DOMAINS", cls.domains),
            scan_interval_s=_float("SCAN_INTERVAL_S", cls.scan_interval_s),
            max_candidates_per_scan=_int("MAX_CANDIDATES_PER_SCAN", cls.max_candidates_per_scan),
            max_cycles=_int("MAX_CYCLES", cls.max_cycles),
            max_hours_to_close=_float("MAX_HOURS_TO_CLOSE", cls.max_hours_to_close),
            min_volume_24h=_dec("MIN_VOLUME_24H", cls.min_volume_24h),
            min_open_interest=_dec("MIN_OPEN_INTEREST", cls.min_open_interest),
            min_liquidity_dollars=_dec("MIN_LIQUIDITY_DOLLARS", cls.min_liquidity_dollars),
            max_spread=_dec("MAX_SPREAD", cls.max_spread),
            min_price=_dec("MIN_PRICE", cls.min_price),
            max_price=_dec("MAX_PRICE", cls.max_price),
            use_price_context=_bool("USE_PRICE_CONTEXT", cls.use_price_context),
            momentum_window_min=_int("MOMENTUM_WINDOW_MIN", cls.momentum_window_min),
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            openai_model=os.getenv("OPENAI_MODEL", cls.openai_model),
            min_confidence=_float("MIN_CONFIDENCE", cls.min_confidence),
            min_edge=_dec("MIN_EDGE", cls.min_edge),
            confirm_mode=os.getenv("CONFIRM_MODE", cls.confirm_mode).strip().lower(),
            enable_trading=_bool("TRADING_ENABLED", cls.enable_trading),
            live_trading=_bool("LIVE_TRADING", cls.live_trading),
            max_stake_per_trade=_dec("MAX_STAKE_PER_TRADE_DOLLARS", cls.max_stake_per_trade),
            max_total_spend=_dec("MAX_TOTAL_SPEND_DOLLARS", cls.max_total_spend),
            max_per_event_spend=_dec("MAX_PER_EVENT_SPEND_DOLLARS", cls.max_per_event_spend),
            deny_series_keywords=_csv("DENY_SERIES_KEYWORDS", cls.deny_series_keywords),
            deny_series_prefixes=_csv("DENY_SERIES_PREFIXES", cls.deny_series_prefixes),
            allow_series_suffixes=_csv("ALLOW_SERIES_SUFFIXES", cls.allow_series_suffixes),
            one_trade_per_event=_bool("ONE_TRADE_PER_EVENT", cls.one_trade_per_event),
            max_entry_price=_dec("MAX_ENTRY_PRICE", cls.max_entry_price),
            min_balance=_dec("MIN_BALANCE_DOLLARS", cls.min_balance),
            use_news=_bool("USE_NEWS", cls.use_news),
            news_domains=_csv("NEWS_DOMAINS", cls.news_domains),
            news_model=os.getenv("NEWS_MODEL", cls.news_model),
            news_tool=os.getenv("NEWS_TOOL", cls.news_tool).strip(),
            news_ttl_min=_int("NEWS_TTL_MIN", cls.news_ttl_min),
            news_timeout_s=_float("NEWS_TIMEOUT_S", cls.news_timeout_s),
            use_scores=_bool("USE_SCORES", cls.use_scores),
            scores_ttl_s=_int("SCORES_TTL_S", cls.scores_ttl_s),
            scores_timeout_s=_float("SCORES_TIMEOUT_S", cls.scores_timeout_s),
        )


# --------------------------------------------------------------------------- #
# Credentials
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Credentials:
    api_key_id: str
    private_key_path: str


def load_credentials() -> Credentials:
    """Resolve Kalshi credentials from the environment, failing fast."""
    api_key_id = os.getenv("KALSHI_API_KEY_ID") or os.getenv("KALSHI_KEY_ID")
    private_key_path = os.getenv("KALSHI_PRIVATE_KEY_PATH")

    missing = []
    if not api_key_id:
        missing.append("KALSHI_KEY_ID (or KALSHI_API_KEY_ID)")
    if not private_key_path:
        missing.append("KALSHI_PRIVATE_KEY_PATH")
    if missing:
        raise SystemExit("Missing env var(s): " + ", ".join(missing))
    if not os.path.isfile(private_key_path):
        raise SystemExit(f"KALSHI_PRIVATE_KEY_PATH not found: {private_key_path!r}")
    return Credentials(api_key_id=api_key_id, private_key_path=private_key_path)

"""Market scanner: turns the raw Kalshi universe into a short, ranked list of
genuinely tradeable candidates.

Design lessons baked in (see post-mortem): MVE/parlay markets dominate the raw
market ordering and are illiquid traps, so we classify every market by its
*series category* (parlays have no series -> excluded) and require real,
two-sided, exitable liquidity plus a near-term ("live") resolution.
"""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING

from pykalshi import MarketStatus

from config import Config, category_to_domain

if TYPE_CHECKING:
    from pykalshi import AsyncKalshiClient

logger = logging.getLogger("trader.scanner")


def _dec(value) -> Decimal | None:
    try:
        if value is None:
            return None
        return Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None


def _hours_until(ts) -> float | None:
    if not ts:
        return None
    try:
        dt = ts if isinstance(ts, datetime) else datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        return (dt - datetime.now(timezone.utc)).total_seconds() / 3600.0
    except Exception:
        return None


@dataclass(frozen=True)
class Candidate:
    ticker: str
    title: str
    yes_label: str          # what a YES resolves to
    rules: str
    category: str
    domain: str
    yes_bid: Decimal
    yes_ask: Decimal
    no_bid: Decimal
    no_ask: Decimal
    yes_bid_size: Decimal
    yes_ask_size: Decimal
    last_price: Decimal | None
    volume_24h: Decimal
    open_interest: Decimal
    liquidity: Decimal
    hours_to_close: float
    spread: Decimal

    @property
    def mid(self) -> Decimal:
        return (self.yes_bid + self.yes_ask) / 2


class Scanner:
    def __init__(self, client: "AsyncKalshiClient", cfg: Config) -> None:
        self._client = client
        self._cfg = cfg
        self._series_domain: dict[str, str] = {}   # series_ticker -> domain
        self._series_category: dict[str, str] = {}  # series_ticker -> category

    async def load_series(self) -> None:
        """Build the series-ticker -> (category, domain) map once at startup."""
        series = await self._client.get_all_series(fetch_all=True)
        mapped = 0
        for s in series:
            tkr = getattr(s, "ticker", None)
            cat = getattr(s, "category", None)
            if not tkr:
                continue
            self._series_category[tkr] = cat or "?"
            domain = category_to_domain(cat, self._cfg.domains)
            if domain:
                self._series_domain[tkr] = domain
                mapped += 1
        logger.info(
            "Loaded %d series; %d map to enabled domains %s",
            len(self._series_category), mapped, self._cfg.domains,
        )

    async def scan(self) -> list[Candidate]:
        if not self._series_domain:
            await self.load_series()

        # mve_filter="exclude" drops the tens of thousands of MVE/parlay markets
        # at the source (they otherwise dominate and make fetch_all very slow).
        markets = await self._client.get_markets(
            status=MarketStatus.OPEN, mve_filter="exclude", fetch_all=True
        )
        stats = {"total": 0, "mve": 0, "domain": 0, "structural": 0, "kept": 0}
        reasons: Counter = Counter()
        candidates: list[Candidate] = []

        for m in markets:
            stats["total"] += 1
            if getattr(m, "mve_collection_ticker", None):
                stats["mve"] += 1
                continue
            series_tkr = self._series_of(m)
            domain = self._series_domain.get(series_tkr) if series_tkr else None
            if domain is None:
                continue
            stats["domain"] += 1

            if self._series_denied(series_tkr, domain):
                reasons["denied_market_type"] += 1
                continue

            cand = self._build(m, domain, series_tkr, reasons)
            if cand is None:
                continue
            stats["structural"] += 1
            candidates.append(cand)

        candidates.sort(key=lambda c: c.volume_24h, reverse=True)
        kept = candidates[: self._cfg.max_candidates_per_scan]
        stats["kept"] = len(kept)
        logger.info(
            "scan: %d markets | %d MVE skipped | %d in-domain | %d passed filters | %d sent to brain",
            stats["total"], stats["mve"], stats["domain"], stats["structural"], stats["kept"],
        )
        if reasons:
            logger.info("filter rejections: %s", dict(reasons.most_common()))
        return kept

    def _series_denied(self, series_tkr: str | None, domain: str) -> bool:
        """Reject market types that historically had no reliable edge: thin
        leagues (by prefix) and sports derivative/prop markets (by keyword)."""
        if not series_tkr:
            return False
        s = series_tkr.upper()
        if any(s.startswith(p) for p in self._cfg.deny_series_prefixes):
            return True
        if domain == "sports":
            # Only game/match WINNER series have a reliable edge; deny all
            # props/derivatives (strikeouts, outs, HRs, starts, totals, spreads).
            suffixes = self._cfg.allow_series_suffixes
            if suffixes and not s.endswith(tuple(suffixes)):
                return True
            if any(k in s for k in self._cfg.deny_series_keywords):
                return True
        return False

    @staticmethod
    def _series_of(m) -> str | None:
        """List-endpoint markets have series_ticker=None; derive it from the
        event_ticker prefix (e.g. 'KXMLBGAME-26JUL04...' -> 'KXMLBGAME')."""
        s = getattr(m, "series_ticker", None)
        if s:
            return s
        evt = getattr(m, "event_ticker", None)
        return evt.split("-")[0] if evt else None

    def _build(self, m, domain: str, series_tkr: str, reasons: Counter | None = None) -> Candidate | None:
        cfg = self._cfg

        def reject(reason: str):
            if reasons is not None:
                reasons[reason] += 1
            return None

        yes_bid = _dec(getattr(m, "yes_bid_dollars", None))
        yes_ask = _dec(getattr(m, "yes_ask_dollars", None))
        if yes_bid is None or yes_ask is None:
            return reject("no_prices")
        # Require a genuine two-sided book.
        if not (Decimal("0") < yes_bid < Decimal("1")) or not (Decimal("0") < yes_ask < Decimal("1")):
            return reject("one_sided")
        spread = yes_ask - yes_bid
        if spread < 0 or spread > cfg.max_spread:
            return reject("wide_spread")

        mid = (yes_bid + yes_ask) / 2
        if mid < cfg.min_price or mid > cfg.max_price:
            return reject("price_range")

        vol24 = _dec(getattr(m, "volume_24h_fp", None)) or Decimal("0")
        oi = _dec(getattr(m, "open_interest_fp", None)) or Decimal("0")
        liq = _dec(getattr(m, "liquidity_dollars", None)) or Decimal("0")
        if vol24 < cfg.min_volume_24h:
            return reject("low_volume")
        if oi < cfg.min_open_interest:
            return reject("low_oi")
        if liq < cfg.min_liquidity_dollars:
            return reject("low_liquidity")

        hrs = _hours_until(getattr(m, "close_time", None))
        if hrs is None or hrs <= 0:
            return reject("bad_close_time")
        if hrs > cfg.max_hours_to_close:
            return reject("closes_too_far")

        yes_bid_size = _dec(getattr(m, "yes_bid_size_fp", None)) or Decimal("0")
        yes_ask_size = _dec(getattr(m, "yes_ask_size_fp", None)) or Decimal("0")
        no_bid = _dec(getattr(m, "no_bid_dollars", None)) or (Decimal("1") - yes_ask)
        no_ask = _dec(getattr(m, "no_ask_dollars", None)) or (Decimal("1") - yes_bid)

        return Candidate(
            ticker=m.ticker,
            title=getattr(m, "title", "") or "",
            yes_label=getattr(m, "yes_sub_title", None) or getattr(m, "subtitle", "") or "",
            rules=getattr(m, "rules_primary", "") or "",
            category=self._series_category.get(series_tkr, "?"),
            domain=domain,
            yes_bid=yes_bid,
            yes_ask=yes_ask,
            no_bid=no_bid,
            no_ask=no_ask,
            yes_bid_size=yes_bid_size,
            yes_ask_size=yes_ask_size,
            last_price=_dec(getattr(m, "last_price_dollars", None)),
            volume_24h=vol24,
            open_interest=oi,
            liquidity=liq,
            hours_to_close=hrs,
            spread=spread,
        )

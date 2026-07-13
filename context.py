"""Evidence-pack provider: gives the brain a live view of 'what's happening now'.

Step 1 (this file) uses Kalshi's OWN recent trades - free, low-latency, already
in the SDK - to compute price momentum and taker order-flow. A market that is
moving *is* the live signal (an in-play goal or breaking story shows up as a
price/volume spike here before a model would know why).

The Evidence.summary string is injected into the brain prompt. This is designed
to be extended: a news layer and a sports-scores layer can append to the same
evidence pack without touching the brain.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING

from config import Config
from news import NewsProvider
from scores import ScoresProvider

if TYPE_CHECKING:
    from pykalshi import AsyncKalshiClient
    from scanner import Candidate

logger = logging.getLogger("trader.context")


def _dec(x) -> Decimal | None:
    try:
        return None if x is None else Decimal(str(x))
    except (InvalidOperation, ValueError, TypeError):
        return None


def _side(taker) -> str:
    """Normalize taker_side to 'yes'/'no'/'?'."""
    v = getattr(taker, "value", taker)
    s = str(v).strip().lower()
    return s if s in ("yes", "no") else "?"


@dataclass
class Evidence:
    window_min: int
    n_trades: int = 0
    volume: Decimal = Decimal("0")
    first_price: Decimal | None = None
    last_price: Decimal | None = None
    high: Decimal | None = None
    low: Decimal | None = None
    yes_taker_vol: Decimal = Decimal("0")
    no_taker_vol: Decimal = Decimal("0")
    parts: list[str] = field(default_factory=list)   # extra layers (news/sports)

    @property
    def change(self) -> Decimal | None:
        if self.first_price is None or self.last_price is None:
            return None
        return self.last_price - self.first_price

    @property
    def summary(self) -> str:
        lines = [self._momentum_line()]
        lines.extend(self.parts)
        return "\n".join(lines)

    def _momentum_line(self) -> str:
        w = self.window_min
        if self.n_trades == 0 or self.first_price is None:
            return f"Kalshi trade flow (last {w}m): no trades - quiet/stale."
        chg = self.change or Decimal("0")
        base = self.first_price if self.first_price else Decimal("1")
        pct = (chg / base * 100) if base else Decimal("0")
        flow = self.yes_taker_vol + self.no_taker_vol
        yes_pct = (self.yes_taker_vol / flow * 100) if flow else Decimal("0")
        if yes_pct >= 60:
            pressure = f"{yes_pct:.0f}% YES-buying (upward pressure)"
        elif yes_pct <= 40:
            pressure = f"{100 - yes_pct:.0f}% NO-buying (downward pressure)"
        else:
            pressure = "balanced flow"
        return (
            f"Kalshi trade flow (last {w}m): {self.n_trades} trades, "
            f"{self.volume:.0f} contracts. Price {self.first_price}->{self.last_price} "
            f"({'+' if chg >= 0 else ''}{chg} / {pct:+.0f}%), range {self.low}-{self.high}. "
            f"Taker flow: {pressure}."
        )


class ContextProvider:
    def __init__(self, client: "AsyncKalshiClient", cfg: Config) -> None:
        self._client = client
        self._cfg = cfg
        self._news = NewsProvider(cfg)
        self._scores = ScoresProvider(cfg)

    async def aclose(self) -> None:
        await self._scores.aclose()

    async def evidence(self, cand: "Candidate") -> Evidence:
        ev = Evidence(window_min=self._cfg.momentum_window_min)
        if self._cfg.use_price_context:
            try:
                await self._add_momentum(cand, ev)
            except Exception as exc:  # noqa: BLE001 - context is best-effort
                logger.warning("price context failed for %s: %s", cand.ticker, exc)
        # Step 3: live game state (sports).  Step 2: web-search news (politics/econ).
        try:
            scores_line = await self._scores.line(cand)
            if scores_line:
                ev.parts.append(scores_line)
        except Exception as exc:  # noqa: BLE001
            logger.debug("scores layer failed for %s: %s", cand.ticker, exc)
        try:
            news_line = await self._news.line(cand)
            if news_line:
                ev.parts.append(news_line)
        except Exception as exc:  # noqa: BLE001
            logger.debug("news layer failed for %s: %s", cand.ticker, exc)
        return ev

    async def _add_momentum(self, cand: "Candidate", ev: Evidence) -> None:
        min_ts = int(time.time()) - self._cfg.momentum_window_min * 60
        trades = await self._client.get_trades(ticker=cand.ticker, min_ts=min_ts, limit=1000)
        rows = sorted(trades, key=lambda t: (getattr(t, "ts", 0) or 0))
        if not rows:
            return

        for t in rows:
            price = _dec(getattr(t, "yes_price_dollars", None))
            size = _dec(getattr(t, "count_fp", None)) or Decimal("0")
            ev.n_trades += 1
            ev.volume += size
            if price is not None:
                ev.high = price if ev.high is None else max(ev.high, price)
                ev.low = price if ev.low is None else min(ev.low, price)
            if _side(getattr(t, "taker_side", None)) == "yes":
                ev.yes_taker_vol += size
            elif _side(getattr(t, "taker_side", None)) == "no":
                ev.no_taker_vol += size

        ev.first_price = _dec(getattr(rows[0], "yes_price_dollars", None))
        ev.last_price = _dec(getattr(rows[-1], "yes_price_dollars", None))

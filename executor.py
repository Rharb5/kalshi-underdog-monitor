"""Order execution for the underdog monitor.

Implements the "buy the underdog leg" directional strategy with strict, layered
risk controls. Trading is OFF unless ``TRADING_ENABLED=true``; even then it runs
in DRY-RUN (simulated) mode and sends nothing until ``LIVE_TRADING=true``.

Strategy:
    When a signal fires, buy the cheap (<= ``underdog_price``) side as a
    directional value bet. To take liquidity we send a marketable IOC limit
    order at that side's current ask (ask = ``1 - opposite_best_bid``), rounded
    up to a whole cent, and capped by ``max_entry_price`` plus a hard per-order
    cost ceiling (``buy_max_cost_dollars``).

Risk controls (all configurable via env):
    * DRY-RUN by default - no orders are sent.
    * Max stake per trade, max total spend, and a minimum balance floor.
    * Max entry price so it only buys genuine underdogs.
    * One position per market per run (no averaging in / no loops).
    * IOC time-in-force: never leaves a resting order on the book.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_DOWN
from typing import TYPE_CHECKING

from pykalshi import Side
from pykalshi.exceptions import KalshiError

if TYPE_CHECKING:  # avoid runtime import cycle; only for type hints
    from pykalshi import AsyncKalshiClient
    from underdog_monitor import Config, Signal

logger = logging.getLogger("underdog_monitor.executor")

CENT = Decimal("0.01")
# Kalshi trading fee ~= ceil(rate * contracts * price * (1 - price)) dollars.
KALSHI_FEE_RATE = Decimal("0.07")


def _ceil_cents(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_CEILING)


def _dec_or_zero(value) -> Decimal:
    try:
        return Decimal("0") if value is None else Decimal(str(value))
    except Exception:  # noqa: BLE001
        return Decimal("0")


@dataclass
class TradePlan:
    """A fully-sized, risk-checked order ready to send (or simulate)."""

    ticker: str
    side: Side
    count: int
    price: Decimal        # limit price in dollars (whole cents)
    gross_cost: Decimal   # price * count
    est_fee: Decimal      # estimated Kalshi fee


class Executor:
    """Turns underdog signals into risk-controlled buy orders."""

    def __init__(self, client: "AsyncKalshiClient", cfg: "Config") -> None:
        self._client = client
        self._cfg = cfg
        self._spent = Decimal("0")            # reserved + filled (conservative)
        self._traded: set[str] = set()        # markets already acted on this run
        self._event_spent: dict[str, Decimal] = {}  # per-game exposure (concentration cap)
        self._tasks: set[asyncio.Task] = set()
        self._balance: Decimal | None = None
        self._cap_logged = False

    @property
    def live(self) -> bool:
        return self._cfg.enable_trading and self._cfg.live_trading

    @staticmethod
    def _event_key(ticker: str) -> str:
        """Group all markets of one underlying game/event (winner, spread, totals
        share the same date+teams segment) so we can cap correlated exposure."""
        parts = ticker.split("-")
        return parts[1] if len(parts) >= 2 else ticker

    def event_remaining(self, ticker: str) -> Decimal:
        """Dollars still deployable on this ticker's underlying event."""
        used = self._event_spent.get(self._event_key(ticker), Decimal("0"))
        return self._cfg.max_per_event_spend - used

    # -- lifecycle -------------------------------------------------------- #
    async def start(self) -> None:
        try:
            bal = await self._client.portfolio.get_balance()
            self._balance = Decimal(bal.balance) / 100  # balance is cents (int)
        except Exception as exc:  # noqa: BLE001 - non-fatal; caps still protect
            logger.warning("Could not fetch balance: %s", exc)

        # Preload existing open positions so we neither re-buy a market we already
        # hold nor exceed the per-event cap given exposure taken in prior runs.
        try:
            positions = await self._client.portfolio.get_positions(fetch_all=True)
            preloaded = 0
            for p in positions:
                tkr = getattr(p, "ticker", None)
                if not tkr or tkr.startswith("KXMVE"):
                    continue
                exp = _dec_or_zero(getattr(p, "market_exposure_dollars", None))
                if exp <= 0:
                    continue
                self._traded.add(tkr)
                key = self._event_key(tkr)
                self._event_spent[key] = self._event_spent.get(key, Decimal("0")) + exp
                preloaded += 1
            if preloaded:
                logger.info("preloaded %d held positions (skip re-buying; count toward per-event cap)", preloaded)
        except Exception as exc:  # noqa: BLE001 - non-fatal
            logger.warning("Could not preload positions: %s", exc)

        mode = "LIVE (real money)" if self.live else "DRY-RUN (simulated)"
        bar = "!" * 60
        logger.info(bar)
        logger.info("TRADING ENABLED - mode: %s", mode)
        logger.info(
            "caps | stake/trade=$%s  total=$%s  max_entry=$%s  min_balance=$%s",
            self._cfg.max_stake_per_trade, self._cfg.max_total_spend,
            self._cfg.max_entry_price, self._cfg.min_balance,
        )
        if self._balance is not None:
            logger.info("account balance: $%s", self._balance)
        if self.live:
            logger.warning("LIVE mode: real orders WILL be placed. Ctrl+C to abort.")
        logger.info(bar)

    async def aclose(self) -> None:
        """Wait for any in-flight order tasks to complete."""
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    # -- two-way API (used by the LLM-brain trader) ----------------------- #
    def remaining_budget(self) -> Decimal:
        """Dollars still deployable this run, bounded by cap AND balance floor."""
        rem = self._cfg.max_total_spend - self._spent
        if self._balance is not None:
            rem = min(rem, self._balance - self._cfg.min_balance)
        return rem

    def already_traded(self, ticker: str) -> bool:
        return ticker in self._traded

    def plan_trade(
        self, ticker: str, side: Side, entry_price: Decimal, available: Decimal
    ) -> TradePlan | None:
        """Size a buy of ``side`` at ``entry_price`` within all caps. No side effects."""
        cfg = self._cfg
        entry = _ceil_cents(entry_price)
        if entry <= 0 or entry > cfg.max_entry_price:
            logger.info("%s: entry $%s outside max_entry $%s; skip.", ticker, entry, cfg.max_entry_price)
            return None

        # One position per underlying game/event: skip if we've already acted on
        # (or hold, via preload) any market for this event.
        if cfg.one_trade_per_event and self._event_spent.get(self._event_key(ticker), Decimal("0")) > 0:
            logger.info("%s: already have exposure on this event; skip.", ticker)
            return None

        budget = min(cfg.max_stake_per_trade, self.remaining_budget(), self.event_remaining(ticker))
        if budget < entry:
            return None

        fee_per = KALSHI_FEE_RATE * entry * (cfg.payout - entry)
        per_contract = entry + fee_per
        max_by_budget = int((budget / per_contract).to_integral_value(ROUND_DOWN))
        count = min(max_by_budget, int(available))
        if count < 1:
            return None

        gross = entry * count
        est_fee = _ceil_cents(KALSHI_FEE_RATE * count * entry * (cfg.payout - entry))
        return TradePlan(ticker, side, count, entry, gross, est_fee)

    async def execute_plan(self, plan: TradePlan) -> dict | None:
        """Reserve budget then send (or simulate) a pre-planned order."""
        if plan.ticker in self._traded:
            logger.info("already traded %s this run; skipping", plan.ticker)
            return None
        reserved = plan.gross_cost + plan.est_fee
        if self._spent + reserved > self._cfg.max_total_spend + CENT:
            logger.warning("skip %s: would exceed total cap $%s", plan.ticker, self._cfg.max_total_spend)
            return None

        self._traded.add(plan.ticker)
        self._spent += reserved
        key = self._event_key(plan.ticker)
        self._event_spent[key] = self._event_spent.get(key, Decimal("0")) + reserved
        if self._balance is not None:
            self._balance -= reserved
        return await self._execute(plan)

    # -- signal intake (called synchronously from the feed handler) ------- #
    def consider(self, sig: "Signal") -> None:
        try:
            self._consider(sig)
        except Exception:  # noqa: BLE001 - never break the feed hot path
            logger.exception("consider() failed for %s", getattr(sig, "ticker", "?"))

    def _consider(self, sig: "Signal") -> None:
        if sig.ticker in self._traded:
            return

        remaining = self._cfg.max_total_spend - self._spent
        if remaining <= 0:
            if not self._cap_logged:
                logger.info(
                    "Total spend cap reached ($%s); no further trades.",
                    self._cfg.max_total_spend,
                )
                self._cap_logged = True
            return

        plan = self._plan(sig, remaining)
        if plan is None:
            return

        # Reserve synchronously so rapid repeat signals can't double-spend.
        self._traded.add(sig.ticker)
        reserved = plan.gross_cost + plan.est_fee
        self._spent += reserved
        if self._balance is not None:
            self._balance -= reserved

        task = asyncio.create_task(self._execute(plan))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    # -- sizing ----------------------------------------------------------- #
    def _plan(self, sig: "Signal", remaining: Decimal) -> TradePlan | None:
        cfg = self._cfg
        yes_ud = sig.yes.price <= cfg.underdog_price
        no_ud = sig.no.price <= cfg.underdog_price

        if yes_ud and no_ud:
            buy_yes = sig.yes.price <= sig.no.price  # take the cheaper leg
        elif yes_ud:
            buy_yes = True
        elif no_ud:
            buy_yes = False
        else:
            return None  # signal guarantees an underdog leg; defensive

        if buy_yes:
            side = Side.YES
            entry = cfg.payout - sig.no.price   # YES ask = 1 - best NO bid
            available = sig.no.size             # fillable size when buying YES
        else:
            side = Side.NO
            entry = cfg.payout - sig.yes.price  # NO ask = 1 - best YES bid
            available = sig.yes.size

        # Round the buy limit UP to a whole cent: valid tick + ensures a fill.
        entry = _ceil_cents(entry)
        if entry <= 0 or entry > cfg.max_entry_price:
            logger.info(
                "%s: entry $%s outside max_entry $%s; skipping trade.",
                sig.ticker, entry, cfg.max_entry_price,
            )
            return None

        budget = min(cfg.max_stake_per_trade, remaining)
        if self._balance is not None:
            budget = min(budget, self._balance - cfg.min_balance)
        if budget < entry:
            return None  # cannot afford even one contract

        fee_per = KALSHI_FEE_RATE * entry * (cfg.payout - entry)
        per_contract = entry + fee_per
        max_by_budget = int((budget / per_contract).to_integral_value(ROUND_DOWN))
        count = min(max_by_budget, int(available))
        if count < 1:
            return None

        gross = entry * count
        est_fee = _ceil_cents(KALSHI_FEE_RATE * count * entry * (cfg.payout - entry))
        return TradePlan(sig.ticker, side, count, entry, gross, est_fee)

    # -- execution -------------------------------------------------------- #
    async def _execute(self, plan: TradePlan) -> dict | None:
        summary = (
            f"BUY {plan.side.value.upper()} x{plan.count} @ ${plan.price} on "
            f"{plan.ticker} (cost ~${plan.gross_cost}, fee ~${plan.est_fee})"
        )

        if not self.live:
            logger.info("[DRY-RUN] would %s", summary)
            return {"dry_run": True, "summary": summary}

        payload = self._v2_payload(plan)
        try:
            resp = await self._client.post("/portfolio/events/orders", payload)
            logger.info(
                "[LIVE] ORDER SENT: %s | order_id=%s fill=%s remaining=%s",
                summary, resp.get("order_id"), resp.get("fill_count"),
                resp.get("remaining_count"),
            )
            return resp
        except KalshiError as exc:
            logger.error("[LIVE] ORDER REJECTED for %s: %s", plan.ticker, exc)
            return None
        except Exception as exc:  # noqa: BLE001
            logger.exception("[LIVE] Error placing order for %s: %s", plan.ticker, exc)
            return None

    def _v2_payload(self, plan: TradePlan) -> dict:
        """Build a Create Order (V2) body for POST /portfolio/events/orders.

        The V2 book is YES-centric: ``bid`` buys YES, ``ask`` sells YES. Buying
        NO at cost ``plan.price`` is economically selling YES at ``1 - price``.
        A marketable IOC limit at that price caps total spend at price*count.
        """
        if plan.side is Side.YES:
            v2_side = "bid"
            yes_price = plan.price                       # buy YES at the ask
        else:
            v2_side = "ask"
            yes_price = self._cfg.payout - plan.price    # sell YES == buy NO
        return {
            "ticker": plan.ticker,
            "client_order_id": uuid.uuid4().hex,
            "side": v2_side,
            "count": f"{plan.count:.2f}",
            "price": str(yes_price.quantize(Decimal("0.0001"))),
            "time_in_force": "immediate_or_cancel",
            "self_trade_prevention_type": "taker_at_cross",
            "post_only": False,
            "reduce_only": False,
            "cancel_order_on_pause": False,
            "subaccount": 0,
            "exchange_index": 0,
        }

"""Real-time Kalshi underdog mispricing monitor.

Streams every open market's order book over Kalshi's WebSocket feed and flags
"underdog" contracts whose top-of-book prices imply a synthetic mispricing.

Strategy (as specified):
    An underdog leg is any side priced <= $0.30 (implied probability <= 30%).
    A contract is flagged when BOTH of the following hold:

        1. best_bid_yes <= 0.30  OR  best_bid_no <= 0.30      (underdog leg)
        2. best_bid_yes + best_bid_no < 0.98                  (joint mispricing)

    The 0.02 gap under $1.00 is a buffer that absorbs Kalshi's trading fees
    and expected slippage. A flag is only raised when the resting size on the
    TOP of BOTH sides clears a configurable minimum (default 50 contracts),
    so alerts reflect liquidity that is actually executable, not dust quotes.

Kalshi order-book semantics:
    Kalshi books are quoted as two arrays of *bids*: YES bids and NO bids.
    There is no separate ask array - a YES bid at price P is the mirror of a
    NO ask at (1 - P). `best_bid_yes` is therefore the highest resting YES bid
    and `best_bid_no` is the highest resting NO bid. See README.md for how to
    switch this module to the classic "buy-both-sides" arbitrage instead.

Architecture:
    * asyncio end to end (AsyncKalshiClient + AsyncFeed).
    * REST bootstrap enumerates all open markets (cursor-paginated).
    * A single multiplexed WebSocket subscription streams every ticker.
    * OrderbookManager keeps an incrementally-updated local book per ticker.
    * A supervisor loop reconnects with exponential backoff + jitter on any
      network fault, on top of the SDK's own internal reconnect.

Run:
    python underdog_monitor.py
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import signal
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Iterable

try:
    from pykalshi import (
        AsyncKalshiClient,
        MarketStatus,
        OrderbookManager,
        OrderbookSnapshotMessage,
        OrderbookDeltaMessage,
    )
    from pykalshi.exceptions import AuthenticationError, KalshiError
except ImportError as exc:  # pragma: no cover - dependency guard
    sys.stderr.write(
        "ERROR: pykalshi is not installed. Run `pip install -r requirements.txt`.\n"
    )
    raise SystemExit(1) from exc

from executor import Executor

logger = logging.getLogger("underdog_monitor")

# Channel that carries both the initial snapshot and incremental deltas.
ORDERBOOK_CHANNEL = "orderbook_delta"

# How many tickers to put in a single subscribe frame. Kalshi accepts large
# batches, but chunking keeps individual frames small and reconnects cheap.
SUBSCRIBE_CHUNK_SIZE = 250


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Config:
    """Tunable thresholds. Every field is overridable via an env var."""

    underdog_price: Decimal = Decimal("0.30")      # implied prob <= 30%
    max_joint_cost: Decimal = Decimal("0.98")      # fee/slippage buffer of 0.02
    min_top_size: Decimal = Decimal("50")          # min contracts on each side
    payout: Decimal = Decimal("1.00")              # binary contract settles at $1
    use_demo: bool = False
    alert_cooldown_s: float = 5.0                  # per-ticker re-alert throttle
    log_level: str = "INFO"

    # --- Execution / trading (all OFF by default) ---
    enable_trading: bool = False                   # TRADING_ENABLED master switch
    live_trading: bool = False                     # LIVE_TRADING; False = dry-run
    max_stake_per_trade: Decimal = Decimal("2.00")
    max_total_spend: Decimal = Decimal("10.00")
    max_entry_price: Decimal = Decimal("0.35")     # skip if underdog ask exceeds this
    min_balance: Decimal = Decimal("1.00")         # never spend below this balance

    @classmethod
    def from_env(cls) -> "Config":
        def _dec(name: str, default: Decimal) -> Decimal:
            raw = os.getenv(name)
            if raw is None or raw.strip() == "":
                return default
            try:
                return Decimal(raw)
            except (InvalidOperation, ValueError):
                logger.warning("Invalid %s=%r; using default %s", name, raw, default)
                return default

        def _bool(name: str, default: bool) -> bool:
            raw = os.getenv(name)
            if raw is None:
                return default
            return raw.strip().lower() in {"1", "true", "yes", "on"}

        return cls(
            underdog_price=_dec("UNDERDOG_MAX_PRICE", cls.underdog_price),
            max_joint_cost=_dec("UNDERDOG_MAX_JOINT_COST", cls.max_joint_cost),
            min_top_size=_dec("UNDERDOG_MIN_TOP_SIZE", cls.min_top_size),
            use_demo=_bool("KALSHI_DEMO", cls.use_demo),
            alert_cooldown_s=float(_dec("UNDERDOG_ALERT_COOLDOWN_S", Decimal("5"))),
            log_level=os.getenv("LOG_LEVEL", cls.log_level).upper(),
            enable_trading=_bool("TRADING_ENABLED", cls.enable_trading),
            live_trading=_bool("LIVE_TRADING", cls.live_trading),
            max_stake_per_trade=_dec("MAX_STAKE_PER_TRADE_DOLLARS", cls.max_stake_per_trade),
            max_total_spend=_dec("MAX_TOTAL_SPEND_DOLLARS", cls.max_total_spend),
            max_entry_price=_dec("MAX_ENTRY_PRICE", cls.max_entry_price),
            min_balance=_dec("MIN_BALANCE_DOLLARS", cls.min_balance),
        )


@dataclass
class Credentials:
    api_key_id: str
    private_key_path: str


def load_credentials() -> Credentials:
    """Resolve Kalshi credentials from the environment.

    Accepts the SDK-native ``KALSHI_API_KEY_ID`` as well as the shorter
    ``KALSHI_KEY_ID`` alias. Fails fast with an actionable message.
    """
    api_key_id = os.getenv("KALSHI_API_KEY_ID") or os.getenv("KALSHI_KEY_ID")
    private_key_path = os.getenv("KALSHI_PRIVATE_KEY_PATH")

    missing = []
    if not api_key_id:
        missing.append("KALSHI_KEY_ID (or KALSHI_API_KEY_ID)")
    if not private_key_path:
        missing.append("KALSHI_PRIVATE_KEY_PATH")
    if missing:
        raise SystemExit(
            "Missing required environment variable(s): "
            + ", ".join(missing)
            + ".\nSet them in your shell or a .env file (see .env.example)."
        )

    if not os.path.isfile(private_key_path):
        raise SystemExit(
            f"KALSHI_PRIVATE_KEY_PATH points to a file that does not exist: "
            f"{private_key_path!r}"
        )

    return Credentials(api_key_id=api_key_id, private_key_path=private_key_path)


# --------------------------------------------------------------------------- #
# Order-book helpers
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TopOfBook:
    price: Decimal
    size: Decimal


def _to_decimal(value: str | Decimal) -> Decimal | None:
    try:
        return Decimal(value)
    except (InvalidOperation, TypeError):
        return None


def best_bid(levels: dict[str, str]) -> TopOfBook | None:
    """Return the highest-priced level (best bid) and its resting size.

    ``levels`` maps a price string to a fixed-point quantity string, exactly
    the representation kept by :class:`pykalshi.OrderbookManager`.
    """
    best: TopOfBook | None = None
    for price_str, size_str in levels.items():
        price = _to_decimal(price_str)
        size = _to_decimal(size_str)
        if price is None or size is None:
            continue
        if best is None or price > best.price:
            best = TopOfBook(price=price, size=size)
    return best


@dataclass(frozen=True)
class Signal:
    ticker: str
    yes: TopOfBook
    no: TopOfBook
    joint_cost: Decimal
    margin: Decimal
    underdog_side: str


# --------------------------------------------------------------------------- #
# Monitor
# --------------------------------------------------------------------------- #
class UnderdogMonitor:
    """Streams order books and emits underdog mispricing alerts."""

    def __init__(self, client: AsyncKalshiClient, config: Config) -> None:
        self._client = client
        self._cfg = config
        self._books: dict[str, OrderbookManager] = {}
        self._tickers: list[str] = []
        self._last_alert: dict[str, float] = {}
        self._stop = asyncio.Event()
        self._executor = Executor(client, config) if config.enable_trading else None

    # -- lifecycle -------------------------------------------------------- #
    def request_stop(self) -> None:
        self._stop.set()

    async def bootstrap_markets(self) -> list[str]:
        """Fetch every open market via REST (cursor-paginated)."""
        logger.info("Fetching open markets from REST ...")
        markets = await self._client.get_markets(
            status=MarketStatus.OPEN, fetch_all=True
        )
        tickers = sorted({m.ticker for m in markets if getattr(m, "ticker", None)})
        self._tickers = tickers
        logger.info("Discovered %d open markets to monitor.", len(tickers))
        return tickers

    async def run(self) -> None:
        """Top-level supervisor: (re)subscribe and stream until stopped."""
        if not self._tickers:
            await self.bootstrap_markets()
        if not self._tickers:
            logger.warning("No open markets found; nothing to monitor.")
            return

        if self._executor is not None:
            await self._executor.start()

        min_backoff = 1.0
        max_backoff = 60.0
        healthy_after = 30.0  # a session that lasts this long counts as healthy
        backoff = min_backoff

        while not self._stop.is_set():
            started = time.monotonic()
            try:
                await self._stream_once()
            except asyncio.CancelledError:
                raise
            except AuthenticationError:
                logger.exception("Authentication failed - check your API credentials.")
                raise
            except Exception as exc:  # noqa: BLE001 - resiliency boundary
                logger.warning("Feed error (%s: %s).", type(exc).__name__, exc)
            else:
                # A clean return (e.g. StopAsyncIteration) is not an error; if we
                # were not asked to stop, treat it as a disconnect and reconnect.
                if self._stop.is_set():
                    break
                logger.warning("Feed stream ended; treating as a disconnect.")

            if self._stop.is_set():
                break

            # Reset backoff after a healthy, long-lived session so a single
            # transient drop does not permanently inflate the reconnect delay.
            if time.monotonic() - started >= healthy_after:
                backoff = min_backoff

            # Exponential backoff with full jitter before the next attempt.
            sleep_for = backoff * (0.5 + random.random() / 2)
            logger.info("Reconnecting in %.1fs ...", sleep_for)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=sleep_for)
            except asyncio.TimeoutError:
                pass
            backoff = min(backoff * 2, max_backoff)

    # -- streaming -------------------------------------------------------- #
    async def _stream_once(self) -> None:
        """Open one feed, replay subscriptions, and consume messages."""
        async with self._client.feed() as feed:
            feed.on(ORDERBOOK_CHANNEL, self._on_orderbook)
            self._subscribe_all(feed)
            logger.info(
                "Subscribed to %d tickers; awaiting order-book updates ...",
                len(self._tickers),
            )
            async for _msg in feed:
                if self._stop.is_set():
                    break

    def _subscribe_all(self, feed) -> None:
        for chunk in _chunked(self._tickers, SUBSCRIBE_CHUNK_SIZE):
            feed.subscribe(ORDERBOOK_CHANNEL, market_tickers=list(chunk))

    # -- message handling ------------------------------------------------- #
    def _on_orderbook(self, msg) -> None:
        ticker = getattr(msg, "market_ticker", None)
        if not ticker:
            return

        book = self._books.get(ticker)
        if book is None:
            book = OrderbookManager(ticker)
            self._books[ticker] = book

        if isinstance(msg, OrderbookSnapshotMessage):
            book.apply_snapshot(msg.yes_dollars, msg.no_dollars)
        elif isinstance(msg, OrderbookDeltaMessage):
            book.apply_delta(msg.side, msg.price_dollars, msg.delta_fp)
        else:  # unknown payload on this channel
            return

        sig = self._evaluate(ticker, book)
        if sig is not None:
            self._emit(sig)
            if self._executor is not None:
                self._executor.consider(sig)

    def _evaluate(self, ticker: str, book: OrderbookManager) -> Signal | None:
        yes = best_bid(book.yes)
        no = best_bid(book.no)
        if yes is None or no is None:
            return None

        cfg = self._cfg
        is_underdog = yes.price <= cfg.underdog_price or no.price <= cfg.underdog_price
        joint_cost = yes.price + no.price
        if not (is_underdog and joint_cost < cfg.max_joint_cost):
            return None

        # Liquidity gate: both top-of-book sizes must clear the minimum so the
        # signal is executable without walking deep into the book (slippage).
        if yes.size < cfg.min_top_size or no.size < cfg.min_top_size:
            return None

        if yes.price <= cfg.underdog_price and no.price <= cfg.underdog_price:
            side = "BOTH"
        elif yes.price <= cfg.underdog_price:
            side = "YES"
        else:
            side = "NO"

        return Signal(
            ticker=ticker,
            yes=yes,
            no=no,
            joint_cost=joint_cost,
            margin=cfg.payout - joint_cost,
            underdog_side=side,
        )

    def _emit(self, sig: Signal) -> None:
        now = time.monotonic()
        last = self._last_alert.get(sig.ticker, 0.0)
        if now - last < self._cfg.alert_cooldown_s:
            return
        self._last_alert[sig.ticker] = now
        print(format_alert(sig), flush=True)


# --------------------------------------------------------------------------- #
# Presentation
# --------------------------------------------------------------------------- #
def format_alert(sig: Signal) -> str:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    depth = min(sig.yes.size, sig.no.size)
    bar = "=" * 64
    return (
        f"\n{bar}\n"
        f"UNDERDOG MISPRICING  [{ts} UTC]   ({sig.underdog_side} leg <= underdog)\n"
        f"{bar}\n"
        f"  Ticker            : {sig.ticker}\n"
        f"  Best YES bid      : ${sig.yes.price:>6.2f}   x {sig.yes.size:>10,.0f}\n"
        f"  Best NO  bid      : ${sig.no.price:>6.2f}   x {sig.no.size:>10,.0f}\n"
        f"  Cumulative cost   : ${sig.joint_cost:>6.2f}\n"
        f"  Implied margin    : ${sig.margin:>6.2f}  ({sig.margin * 100:.1f} cents / contract)\n"
        f"  Executable depth  : {depth:>,.0f} contracts (min of both sides)\n"
        f"{bar}"
    )


def _chunked(items: list[str], size: int) -> Iterable[list[str]]:
    for i in range(0, len(items), size):
        yield items[i:i + size]


# --------------------------------------------------------------------------- #
# Entrypoint
# --------------------------------------------------------------------------- #
def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


async def _amain() -> None:
    # dotenv is optional but convenient for local runs.
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    config = Config.from_env()
    _configure_logging(config.log_level)
    creds = load_credentials()

    logger.info(
        "Starting underdog monitor | underdog<=$%s | joint<$%s | min_size=%s | env=%s | trading=%s",
        config.underdog_price,
        config.max_joint_cost,
        config.min_top_size,
        "DEMO" if config.use_demo else "PROD",
        ("LIVE" if config.live_trading else "DRY-RUN") if config.enable_trading else "OFF",
    )

    client = AsyncKalshiClient(
        api_key_id=creds.api_key_id,
        private_key_path=creds.private_key_path,
        demo=config.use_demo,
    )
    monitor = UnderdogMonitor(client, config)

    _install_signal_handlers(monitor)

    try:
        await monitor.run()
    finally:
        if monitor._executor is not None:
            await monitor._executor.aclose()
        await client.aclose()
        logger.info("Shutdown complete.")


def _install_signal_handlers(monitor: UnderdogMonitor) -> None:
    loop = asyncio.get_running_loop()
    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is None:
            continue
        try:
            loop.add_signal_handler(sig, monitor.request_stop)
        except NotImplementedError:
            # add_signal_handler is unavailable on Windows event loops; the
            # KeyboardInterrupt fallback in main() handles Ctrl+C there.
            pass


def main() -> None:
    try:
        asyncio.run(_amain())
    except KeyboardInterrupt:
        print("\nInterrupted - exiting.", file=sys.stderr)
    except (KalshiError, SystemExit) as exc:
        print(f"\nFatal: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()

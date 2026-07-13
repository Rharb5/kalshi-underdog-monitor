"""LLM-brain, two-way, confirm-before-trade Kalshi trading system.

Pipeline every SCAN_INTERVAL_S:
    scan  -> liquid, single-event, live candidates in enabled domains
    brain -> OpenAI estimates fair value + recommends YES/NO/PASS + thesis
    edge  -> validate confidence & numeric edge vs live prices
    confirm -> human approves each trade
    execute -> two-way IOC order within hard risk caps

Trading is OFF unless TRADING_ENABLED=true, DRY-RUN unless LIVE_TRADING=true.

Run:
    python trader.py
"""
from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys
from decimal import Decimal

try:
    from pykalshi import AsyncKalshiClient, Side
    from pykalshi.exceptions import AuthenticationError, KalshiError
except ImportError as exc:  # pragma: no cover
    sys.stderr.write("ERROR: pykalshi not installed. `pip install -r requirements.txt`.\n")
    raise SystemExit(1) from exc

from brain import Brain, Decision
from config import Config, load_credentials
from confirm import confirm
from context import ContextProvider
from executor import Executor
from scanner import Candidate, Scanner

logger = logging.getLogger("trader")


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Silence per-request HTTP chatter from dependencies.
    for noisy in ("httpx", "httpcore", "openai", "websockets"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


class Trader:
    def __init__(self, client: AsyncKalshiClient, cfg: Config) -> None:
        self._client = client
        self._cfg = cfg
        self._scanner = Scanner(client, cfg)
        self._context = ContextProvider(client, cfg)
        self._brain = Brain(cfg)
        self._executor = Executor(client, cfg)
        self._stop = asyncio.Event()

    def request_stop(self) -> None:
        self._stop.set()

    async def run(self) -> None:
        await self._executor.start()
        await self._scanner.load_series()
        logger.info(
            "brain=%s | domains=%s | scan=%.0fs | min_conf=%.2f | min_edge=%s | confirm=%s",
            self._cfg.openai_model, self._cfg.domains, self._cfg.scan_interval_s,
            self._cfg.min_confidence, self._cfg.min_edge, self._cfg.confirm_mode,
        )

        cycles = 0
        while not self._stop.is_set():
            try:
                await self._cycle()
            except AuthenticationError:
                logger.exception("Auth failed - check credentials.")
                raise
            except Exception as exc:  # noqa: BLE001 - resiliency boundary
                logger.warning("scan cycle error (%s: %s)", type(exc).__name__, exc)

            cycles += 1
            if self._cfg.max_cycles and cycles >= self._cfg.max_cycles:
                logger.info("reached MAX_CYCLES=%d; stopping.", self._cfg.max_cycles)
                break

            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self._cfg.scan_interval_s)
            except asyncio.TimeoutError:
                pass

    async def _cycle(self) -> None:
        if self._executor.remaining_budget() < self._cfg.min_price:
            logger.info("budget exhausted ($%s remaining); scanning only.",
                        self._executor.remaining_budget())

        candidates = await self._scanner.scan()
        for cand in candidates:
            if self._stop.is_set():
                break
            if self._executor.already_traded(cand.ticker):
                continue
            if self._executor.remaining_budget() < self._cfg.min_price:
                break
            await self._consider(cand)

    async def _consider(self, cand: Candidate) -> None:
        ev = await self._context.evidence(cand)
        decision = await self._brain.evaluate(cand, ev.summary)
        logger.info(
            "%s [%s] fair=%.2f mkt=%.2f -> %s (conf %.2f) | %s",
            cand.ticker[:38], cand.domain, float(decision.fair_value), float(cand.mid),
            decision.side, decision.confidence, decision.thesis[:90],
        )

        if not decision.is_trade:
            return
        if decision.confidence < self._cfg.min_confidence:
            logger.info("  skip: confidence %.2f < %.2f", decision.confidence, self._cfg.min_confidence)
            return

        side, entry, available, edge = self._side_math(cand, decision)
        if edge < self._cfg.min_edge:
            logger.info("  skip: edge %.3f < %s", float(edge), self._cfg.min_edge)
            return

        plan = self._executor.plan_trade(cand.ticker, side, entry, available)
        if plan is None:
            logger.info("  skip: no fillable size within caps")
            return

        proposal = self._format_proposal(cand, decision, plan, edge, ev.summary)
        if await confirm(self._cfg, proposal):
            await self._executor.execute_plan(plan)

    def _side_math(self, cand: Candidate, d: Decision):
        """Return (Side, entry_price, available_size, edge) for the chosen side."""
        if d.side == "YES":
            entry = cand.yes_ask
            available = cand.yes_ask_size
            edge = d.fair_value - cand.yes_ask
            return Side.YES, entry, available, edge
        entry = Decimal("1") - cand.yes_bid            # NO ask
        available = cand.yes_bid_size
        edge = (Decimal("1") - d.fair_value) - entry
        return Side.NO, entry, available, edge

    def _format_proposal(self, cand: Candidate, d: Decision, plan, edge: Decimal, evidence: str = "") -> str:
        bar = "=" * 68
        mode = "LIVE (real money)" if self._executor.live else "DRY-RUN"
        ev_block = f"  LIVE     : {evidence}\n" if evidence.strip() else ""
        return (
            f"{bar}\n"
            f"TRADE PROPOSAL  [{mode}]  domain={cand.domain}\n"
            f"{bar}\n"
            f"  Market   : {cand.title}\n"
            f"  YES if   : {cand.yes_label}\n"
            f"  Resolves : {cand.hours_to_close:.1f}h | vol24h {cand.volume_24h} | OI {cand.open_interest}\n"
            f"  Prices   : YES bid ${cand.yes_bid} / ask ${cand.yes_ask}  (spread ${cand.spread})\n"
            f"{ev_block}"
            f"  BRAIN    : fair P(YES)={float(d.fair_value):.2f} vs market {float(cand.mid):.2f} "
            f"| confidence {d.confidence:.2f}\n"
            f"  THESIS   : {d.thesis}\n"
            f"  RISK     : {d.risk}\n"
            f"  ORDER    : BUY {plan.side.value.upper()} x{plan.count} @ ${plan.price} "
            f"= ${plan.gross_cost} (+~${plan.est_fee} fee) | edge {float(edge):.3f}\n"
            f"{bar}"
        )


async def _amain() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    cfg = Config.from_env()
    _configure_logging(cfg.log_level)
    creds = load_credentials()

    client = AsyncKalshiClient(
        api_key_id=creds.api_key_id,
        private_key_path=creds.private_key_path,
        demo=cfg.use_demo,
    )
    trader = Trader(client, cfg)

    loop = asyncio.get_running_loop()
    for name in ("SIGINT", "SIGTERM"):
        s = getattr(signal, name, None)
        if s is None:
            continue
        try:
            loop.add_signal_handler(s, trader.request_stop)
        except NotImplementedError:
            pass  # Windows: KeyboardInterrupt handles Ctrl+C

    try:
        await trader.run()
    finally:
        await trader._context.aclose()
        await trader._executor.aclose()
        await client.aclose()
        logger.info("Shutdown complete.")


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

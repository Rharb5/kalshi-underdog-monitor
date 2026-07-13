"""The 'brain': an LLM reasoning layer over each candidate market.

Given a scanned Candidate, it asks an OpenAI model to estimate the true YES
probability and recommend a side (YES / NO / PASS) with a written thesis and the
key risk. The trader validates the numeric edge against live prices before ever
proposing a trade, so the model's job is reasoning + a fair-value estimate, not
raw arithmetic.

Note: the model reasons from the market description + its own knowledge. It does
NOT have live scores/news unless a context feed is wired in (cfg.use_news is a
placeholder hook). Treat low-confidence in-play calls with skepticism; the human
confirm gate is the backstop.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING

from config import Config

if TYPE_CHECKING:
    from scanner import Candidate

logger = logging.getLogger("trader.brain")

SYSTEM_PROMPT = (
    "You are a disciplined, skeptical prediction-market analyst trading on "
    "Kalshi (binary contracts settling at $1.00 for YES, $0 for NO). For each "
    "market you estimate the TRUE probability that YES resolves, then decide if "
    "the market price offers a real edge. "
    "Markets are usually efficient: the current price already reflects public "
    "information AND recent momentum. A price that has been rising is NOT by "
    "itself a reason to buy - that is momentum-chasing and loses money. Only "
    "deviate from the market price when you have a reasonable read that it is "
    "mispriced - you do NOT need certainty or a named catalyst, your own "
    "probability estimate is enough. TAKE A SIDE whenever your fair value "
    "differs from the price by a meaningful margin; only PASS when the price "
    "looks genuinely fair or you truly have no view. "
    "Distinguish the KINDS of evidence you are given: 'Kalshi trade flow' "
    "(momentum/order-flow) is USUALLY already priced - do not chase it. But "
    "'LIVE SCORES' (real game state) and 'NEWS (web search)' (dated, sourced "
    "facts) are REAL-WORLD information that the market price may not have fully "
    "absorbed yet - when such evidence clearly conflicts with the current price "
    "(e.g. the YES team is winning late but YES is still cheap, or a poll/ruling "
    "shifts the outcome), that IS a legitimate edge and you should act on it. "
    "Never invent facts: only use live scores or news that are explicitly "
    "provided in the evidence; if none are given, do not assume them. "
    "Respond ONLY with a single JSON object, no prose."
)

JSON_SCHEMA_HINT = (
    '{"fair_value": <float 0..1, your true P(YES)>, '
    '"side": "YES" | "NO" | "PASS", '
    '"confidence": <float 0..1>, '
    '"thesis": "<=280 chars: why this is a trade or why PASS", '
    '"risk": "<=200 chars: the main way you are wrong"}'
)


@dataclass(frozen=True)
class Decision:
    side: str                # "YES" | "NO" | "PASS"
    fair_value: Decimal      # model's P(YES)
    confidence: float
    thesis: str
    risk: str
    error: str | None = None

    @property
    def is_trade(self) -> bool:
        return self.side in ("YES", "NO")


def _pass(reason: str, error: str | None = None) -> Decision:
    return Decision("PASS", Decimal("0"), 0.0, reason, "", error=error)


class Brain:
    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg
        if not cfg.openai_api_key:
            raise SystemExit(
                "OPENAI_API_KEY is not set. Add it to your .env to enable the brain."
            )
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise SystemExit(
                "openai package not installed. Run `pip install -r requirements.txt`."
            ) from exc
        self._client = AsyncOpenAI(api_key=cfg.openai_api_key)

    def _user_prompt(self, c: "Candidate", evidence: str = "") -> str:
        no_ask = Decimal("1") - c.yes_bid
        ev_block = f"\nLIVE EVIDENCE:\n{evidence}\n" if evidence.strip() else ""
        return (
            f"MARKET: {c.title}\n"
            f"YES resolves if: {c.yes_label}\n"
            f"Domain/category: {c.domain} / {c.category}\n"
            f"Resolution rules: {c.rules[:600]}\n"
            f"Resolves in: {c.hours_to_close:.1f} hours\n"
            f"Live order book (in $/contract):\n"
            f"  - Buy YES now costs ~${c.yes_ask} (YES ask)\n"
            f"  - Buy NO now costs ~${no_ask} (NO ask = 1 - YES bid)\n"
            f"  - Last traded: {c.last_price}\n"
            f"  - Market-implied P(YES) ~= {c.mid:.2f}\n"
            f"24h volume: {c.volume_24h} contracts | open interest: {c.open_interest}\n"
            f"{ev_block}\n"
            f"Interpret the live evidence carefully: recent momentum and one-sided "
            f"flow are USUALLY already reflected in the current price, so they are "
            f"NOT by themselves an edge. Treat momentum as an opportunity only if "
            f"the current ask is clearly BELOW where the contract is actively "
            f"trading (a capturable lag) or a specific real-world catalyst justifies "
            f"it - otherwise do not move your fair value far from the market price. "
            f"Estimate the true P(YES). Take a side if buying YES at ${c.yes_ask} "
            f"or NO at ${no_ask} has a reasonable edge vs your fair value; only "
            f"PASS when the price looks fair. Reply as JSON exactly:\n{JSON_SCHEMA_HINT}"
        )

    async def evaluate(self, c: "Candidate", evidence: str = "") -> Decision:
        try:
            resp = await self._client.chat.completions.create(
                model=self._cfg.openai_model,
                temperature=0.2,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": self._user_prompt(c, evidence)},
                ],
            )
            content = resp.choices[0].message.content or "{}"
            return self._parse(content)
        except Exception as exc:  # noqa: BLE001 - never crash the loop on a bad call
            logger.warning("brain call failed for %s: %s", c.ticker, exc)
            return _pass("brain error; skipping", error=str(exc))

    def _parse(self, content: str) -> Decision:
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            return _pass("unparseable brain response", error=content[:200])

        side = str(data.get("side", "PASS")).strip().upper()
        if side not in ("YES", "NO", "PASS"):
            side = "PASS"
        try:
            fair = Decimal(str(data.get("fair_value", "0")))
        except (InvalidOperation, ValueError):
            fair = Decimal("0")
        fair = max(Decimal("0"), min(Decimal("1"), fair))
        try:
            conf = float(data.get("confidence", 0.0))
        except (TypeError, ValueError):
            conf = 0.0
        conf = max(0.0, min(1.0, conf))

        return Decision(
            side=side,
            fair_value=fair,
            confidence=conf,
            thesis=str(data.get("thesis", ""))[:280],
            risk=str(data.get("risk", ""))[:200],
        )

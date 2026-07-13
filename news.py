"""Step 2: news layer - real, unpriced catalysts for the brain.

Sports markets are efficient and momentum is already priced, so pure price data
rarely yields edge (see the first live run: brain PASSed everything). Politics,
elections and economics markets move on *information* - polls, rulings, data
releases, announcements - that a language model can actually fetch and reason
about. This module runs an OpenAI web search per event and distills it into a
short, dated, factual line appended to the evidence pack.

Best-effort and cost-aware: gated to news-relevant domains, one search per event
(both legs share the cache), TTL'd, and bounded by a timeout. Any failure yields
no line rather than crashing the cycle.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING

from config import Config

if TYPE_CHECKING:
    from scanner import Candidate

logger = logging.getLogger("trader.news")

_NO_NEWS = "No material news."


def _event_key(ticker: str) -> str:
    """Both legs of an event (…-YES / …-NO / -TEX / -CLE) share one search."""
    parts = ticker.split("-")
    return "-".join(parts[:-1]) if len(parts) > 1 else ticker


class NewsProvider:
    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg
        self._cache: dict[str, tuple[float, str | None]] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._client = None            # lazily created AsyncOpenAI
        self._tool_broken = False      # disable after an unrecoverable tool error

    def _ensure(self):
        if self._client is None:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(api_key=self._cfg.openai_api_key)
        return self._client

    async def line(self, cand: "Candidate") -> str | None:
        cfg = self._cfg
        if not cfg.use_news or self._tool_broken or not cfg.openai_api_key:
            return None
        if cand.domain not in cfg.news_domains:
            return None

        key = _event_key(cand.ticker)
        now = time.time()
        cached = self._cache.get(key)
        if cached and now - cached[0] < cfg.news_ttl_min * 60:
            return cached[1]

        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            cached = self._cache.get(key)
            if cached and time.time() - cached[0] < cfg.news_ttl_min * 60:
                return cached[1]
            line = await self._search(cand)
            self._cache[key] = (time.time(), line)
            return line

    def _prompt(self, c: "Candidate") -> str:
        return (
            "Search the web for the most recent, material developments (ideally "
            "the last 72 hours) that affect the outcome of this prediction market.\n"
            f"MARKET: {c.title}\n"
            f"YES resolves if: {c.yes_label}\n"
            f"Category: {c.category}. Resolves in ~{c.hours_to_close:.0f} hours.\n\n"
            "Reply in <=280 characters with concrete, DATED facts only (polls with "
            "numbers, official announcements, data releases, rulings, injuries, "
            "vote counts) that change the probability. Cite the source outlet "
            f"inline. If nothing material is found, reply EXACTLY: {_NO_NEWS} "
            "Never speculate or invent facts."
        )

    async def _search(self, c: "Candidate") -> str | None:
        try:
            client = self._ensure()
            resp = await asyncio.wait_for(
                client.responses.create(
                    model=self._cfg.news_model,
                    tools=[{"type": self._cfg.news_tool}],
                    input=self._prompt(c),
                    max_output_tokens=400,
                ),
                timeout=self._cfg.news_timeout_s,
            )
            text = (getattr(resp, "output_text", "") or "").strip()
        except asyncio.TimeoutError:
            logger.debug("news search timed out for %s", c.ticker)
            return None
        except Exception as exc:  # noqa: BLE001 - best-effort
            msg = str(exc)
            if "tool" in msg.lower() and self._cfg.news_tool in msg:
                logger.warning(
                    "web_search tool '%s' rejected by API; disabling news layer. "
                    "Try NEWS_TOOL=web_search_preview. (%s)", self._cfg.news_tool, msg,
                )
                self._tool_broken = True
            else:
                logger.debug("news search failed for %s: %s", c.ticker, exc)
            return None

        if not text:
            return None
        if text.strip().rstrip(".").lower() == _NO_NEWS.rstrip(".").lower():
            return "NEWS (web search): no material catalysts found in recent news."
        return f"NEWS (web search): {text[:280]}"

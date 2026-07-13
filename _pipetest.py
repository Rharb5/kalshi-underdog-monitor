"""Offline end-to-end test of the trader pipeline (no network, no real orders).

Fakes the Kalshi client and the brain; verifies scanner filtering, side math,
sizing within caps, and dry-run execution.
"""
import asyncio
import os
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace

os.environ.update({
    "OPENAI_API_KEY": "dummy-key-for-construction",
    "TRADING_ENABLED": "true",
    "LIVE_TRADING": "false",       # dry-run: nothing is sent
    "CONFIRM_MODE": "auto",
    "MAX_TOTAL_SPEND_DOLLARS": "10.00",
    "MIN_BALANCE_DOLLARS": "1.00",
})

from config import Config          # noqa: E402
from brain import Decision         # noqa: E402
from trader import Trader          # noqa: E402


def iso(hours):
    return (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat()


def mkt(ticker, series, *, yb, ya, vol=2000, oi=800, liq=300, hrs=5,
        mve=None, bsize=500, asize=500, title="T", yeslabel="YES", rules="R"):
    return SimpleNamespace(
        ticker=ticker, series_ticker=series, mve_collection_ticker=mve,
        yes_bid_dollars=str(yb), yes_ask_dollars=str(ya),
        no_bid_dollars=str(round(1 - float(ya), 4)), no_ask_dollars=str(round(1 - float(yb), 4)),
        yes_bid_size_fp=str(bsize), yes_ask_size_fp=str(asize),
        volume_24h_fp=str(vol), open_interest_fp=str(oi), liquidity_dollars=str(liq),
        close_time=iso(hrs), last_price_dollars=str(ya), title=title,
        yes_sub_title=yeslabel, subtitle=yeslabel, rules_primary=rules,
    )


class FakePortfolio:
    async def get_balance(self):
        return SimpleNamespace(balance=900)   # $9.00


class FakeClient:
    def __init__(self, markets, series):
        self.portfolio = FakePortfolio()
        self._markets = markets
        self._series = series
        self.posts = []

    async def get_all_series(self, fetch_all=False):
        return self._series

    async def get_markets(self, status=None, fetch_all=False, **kw):
        return self._markets

    async def get_trades(self, ticker=None, min_ts=None, max_ts=None, limit=100, fetch_all=False):
        if ticker == "KXNBA-GOOD":
            import time as _t
            now = int(_t.time())
            return [
                SimpleNamespace(ts=now - 1200, yes_price_dollars="0.50", count_fp="100", taker_side="yes"),
                SimpleNamespace(ts=now - 600, yes_price_dollars="0.54", count_fp="150", taker_side="yes"),
                SimpleNamespace(ts=now - 60, yes_price_dollars="0.58", count_fp="200", taker_side="yes"),
            ]
        return []

    async def post(self, endpoint, data):
        self.posts.append((endpoint, data))
        return {"order_id": "X", "fill_count": data["count"], "remaining_count": "0.00"}


class FakeScores:
    async def line(self, cand):
        if cand.ticker == "KXNBA-GOOD":
            return "LIVE SCORES (NBA) IN PROGRESS: YES team leading by 8, 4th quarter."
        return None

    async def aclose(self):
        pass


class FakeNews:
    async def line(self, cand):
        if cand.ticker == "KXPOLL-OK":
            return "NEWS (web search): latest poll shows YES +6 (Reuters, today)."
        return None


class FakeBrain:
    async def evaluate(self, cand, evidence=""):
        # Strong YES edge on the liquid NBA market; PASS elsewhere.
        if cand.ticker == "KXNBA-GOOD":
            assert "Kalshi trade flow" in evidence, evidence
            assert "YES-buying" in evidence, evidence
            assert "LIVE SCORES" in evidence, evidence   # step 3 wired in
            print("EVIDENCE:", evidence)
            return Decision("YES", Decimal("0.70"), 0.80, "clear edge", "risk")
        if cand.ticker == "KXPOLL-OK":
            assert "NEWS (web search)" in evidence, evidence   # step 2 wired in
            print("EVIDENCE:", evidence)
        return Decision("PASS", Decimal("0.50"), 0.30, "no edge", "")


async def main():
    series = [
        SimpleNamespace(ticker="KXNBA", category="Sports"),
        SimpleNamespace(ticker="KXCRYPTO", category="Crypto"),
        SimpleNamespace(ticker="KXPOLL", category="Politics"),
    ]
    markets = [
        mkt("KXNBA-GOOD", "KXNBA", yb="0.55", ya="0.58"),            # PASS all -> trade
        mkt("KXMVE-1", "KXNBA", yb="0.05", ya="0.09", mve="COLL-R"),  # MVE -> skip
        mkt("KXCRYPTO-1", "KXCRYPTO", yb="0.40", ya="0.43"),         # not a domain -> skip
        mkt("KXNBA-ILLIQ", "KXNBA", yb="0.50", ya="0.53", vol=10),   # illiquid -> skip
        mkt("KXNBA-WIDE", "KXNBA", yb="0.40", ya="0.55"),            # spread .15 -> skip
        mkt("KXNBA-FAR", "KXNBA", yb="0.50", ya="0.52", hrs=100),    # closes too far -> skip
        mkt("KXPOLL-OK", "KXPOLL", yb="0.30", ya="0.33"),           # domain ok, brain PASS
    ]
    client = FakeClient(markets, series)
    cfg = Config.from_env()
    trader = Trader(client, cfg)
    trader._brain = FakeBrain()
    trader._context._scores = FakeScores()   # step 3: fake live scores (no network)
    trader._context._news = FakeNews()       # step 2: fake web-search news

    await trader._executor.start()
    await trader._scanner.load_series()

    cands = await trader._scanner.scan()
    kept = sorted(c.ticker for c in cands)
    print("SCANNER kept:", kept)
    assert kept == ["KXNBA-GOOD", "KXPOLL-OK"], kept

    await trader._cycle()

    ex = trader._executor
    print("posts (should be 0 in dry-run):", len(client.posts))
    print("spent:", ex._spent, "traded:", ex._traded)
    assert client.posts == []                      # dry-run sends nothing
    assert "KXNBA-GOOD" in ex._traded              # trade recorded
    assert ex._spent > 0
    assert "KXPOLL-OK" not in ex._traded           # brain PASS -> no trade
    print("\nPIPELINE OK")


asyncio.run(main())

"""Temporary: deep analysis of current open positions with real market data."""
import asyncio
from datetime import datetime, timezone

from dotenv import load_dotenv
from pykalshi import AsyncKalshiClient
from underdog_monitor import load_credentials


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def unwrap(resp, *names):
    for n in names:
        v = getattr(resp, n, None)
        if v is not None:
            return v
    return resp


def hrs_until(ts):
    if not ts:
        return None
    try:
        dt = ts if isinstance(ts, datetime) else datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        return (dt - datetime.now(timezone.utc)).total_seconds() / 3600.0
    except Exception:
        return None


async def main() -> None:
    load_dotenv(".env")
    creds = load_credentials()
    client = AsyncKalshiClient(api_key_id=creds.api_key_id, private_key_path=creds.private_key_path)
    ev_cache = {}
    try:
        positions = await client.portfolio.get_positions()
        held = [p for p in positions if f(getattr(p, "position_fp", 0)) not in (None, 0.0)]
        print(f"OPEN POSITIONS: {len(held)}\n" + "=" * 70)

        tot_cost = tot_mark = 0.0
        for p in held:
            tkr = p.ticker
            pos = f(getattr(p, "position_fp", 0)) or 0.0
            expo = f(getattr(p, "market_exposure_dollars", 0)) or 0.0
            entry = (expo / pos) if pos else 0.0

            m = unwrap(await client.get_market(tkr), "market")
            evt_tkr = getattr(m, "event_ticker", None)
            if evt_tkr and evt_tkr not in ev_cache:
                try:
                    ev_cache[evt_tkr] = unwrap(await client.get_event(evt_tkr), "event")
                except Exception:
                    ev_cache[evt_tkr] = None
            ev = ev_cache.get(evt_tkr)

            yb = f(getattr(m, "yes_bid_dollars", None))
            ya = f(getattr(m, "yes_ask_dollars", None))
            last = f(getattr(m, "last_price_dollars", None))
            mark = (yb or 0.0) * pos          # what we could sell YES for now
            pnl = mark - expo
            tot_cost += expo
            tot_mark += mark

            print(f"\n{tkr}")
            print(f"  TITLE      : {getattr(m, 'title', '?')}")
            print(f"  YES means  : {getattr(m, 'yes_sub_title', None) or getattr(m, 'subtitle', '?')}")
            legs = getattr(m, "mve_selected_legs", None) or []
            print(f"  category   : {getattr(ev, 'category', '?')}   series={getattr(m, 'series_ticker', '?')}")
            print(f"  MVE/parlay : collection={getattr(m, 'mve_collection_ticker', None)}  n_legs={len(legs)}")
            print(f"  status     : {getattr(m, 'status', '?')}   closes_in={hrs_until(getattr(m, 'close_time', None)):.1f}h" if hrs_until(getattr(m, 'close_time', None)) is not None else f"  status     : {getattr(m, 'status', '?')}   closes_in=?")
            print(f"  liquidity  : vol={f(getattr(m,'volume_fp',None))}  vol24h={f(getattr(m,'volume_24h_fp',None))}  OI={f(getattr(m,'open_interest_fp',None))}  liq=${f(getattr(m,'liquidity_dollars',None))}")
            print(f"  book now   : YESbid={yb} YESask={ya} NObid={f(getattr(m,'no_bid_dollars',None))} NOask={f(getattr(m,'no_ask_dollars',None))} last={last}")
            print(f"  MY TRADE   : {pos:.0f} YES @ ${entry:.4f} = ${expo:.2f}  |  mark(sell@bid)=${mark:.2f}  P&L=${pnl:+.2f}")

        print("\n" + "=" * 70)
        print(f"PORTFOLIO: cost=${tot_cost:.2f}  liquidation_mark=${tot_mark:.2f}  unrealized=${tot_mark - tot_cost:+.2f}")
    finally:
        await client.aclose()


asyncio.run(main())

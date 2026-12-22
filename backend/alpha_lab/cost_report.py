"""Where the cost per trade comes from, and how much of it is assumed rather than measured."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sqlalchemy import select

from . import costs
from .config import ResearchConfig
from .data.store import load_bars
from .db import FutureQuote, OptionSnapshot, now_ist


def measured_spread(session, symbol: str) -> dict | None:
    rows = session.execute(select(FutureQuote.bid, FutureQuote.ask).where(FutureQuote.symbol == symbol)).all()
    if not rows:
        return None
    q = pd.DataFrame(rows, columns=["bid", "ask"]).astype(float)
    half = (q.ask - q.bid) / 2 / ((q.ask + q.bid) / 2) * 1e4
    return {"quotes": len(q), "median": float(half.median()), "p90": float(half.quantile(.9)), "mean": float(half.mean())}


def option_route(session, symbol: str) -> dict | None:
    """Cost of the same exposure through an at-the-money option, from the latest recorded chain with bid and ask."""
    o = OptionSnapshot
    last = session.scalar(select(o.ts).where(o.symbol == symbol, o.bid > 0, o.ask > 0).order_by(o.ts.desc()).limit(1))
    if last is None:
        return None
    q = pd.DataFrame(session.execute(select(o.expiry, o.strike, o.right, o.bid, o.ask).where(o.symbol == symbol, o.ts == last)).all(),
                     columns=["expiry", "strike", "right", "bid", "ask"])
    q = q[(q.bid > 0) & (q.ask > 0) & (pd.to_datetime(q.expiry) > pd.Timestamp(last).normalize())]
    if q.empty:
        return None
    q = q[q.expiry == q.expiry.min()]
    mid = (q.bid + q.ask) / 2
    # At-the-money: where call and put mids are closest.
    p = q.assign(mid=mid).pivot_table(index="strike", columns="right", values="mid").dropna()
    if p.empty:
        return None
    k = (p.CE - p.PE).abs().idxmin()
    spot = k + p.loc[k, "CE"] - p.loc[k, "PE"]
    out = {}
    for right in ("CE", "PE"):
        r = q[(q.strike == k) & (q.right == right)].iloc[0]
        out[right] = costs.option_round_trip_bps((r.bid + r.ask) / 2, (r.ask - r.bid) / 2, spot, .5, symbol, last.date())
    return {"at": last.isoformat(), "strike": float(k), "expiry": str(q.expiry.iloc[0]), **out}


def report(session, symbol: str, cfg: ResearchConfig | None = None) -> dict:
    cfg = cfg or ResearchConfig(symbol=symbol)
    bars = load_bars(session, symbol, "FUT")
    if bars.empty:
        return {"symbol": symbol, "error": "No futures bars stored."}
    price, today = float(bars.close.iloc[-1]), now_ist().date()
    b = costs.futures_breakdown(price, symbol, today, cfg.lots, cfg.slippage_bps)
    spread = measured_spread(session, symbol)
    out = {"symbol": symbol, "breakdown": b, "assumed_slippage_per_side": cfg.slippage_bps, "measured_spread": spread,
           "option_route": option_route(session, symbol)}
    if spread:
        # Measured half-spread is a floor for slippage per side: market impact comes on top.
        out["measured_total"] = b["statutory"] + b["brokerage"] + 2 * spread["median"]
    return out


def format_report(r: dict) -> str:
    if "error" in r:
        return f"{r['symbol']}: {r['error']}"
    b = r["breakdown"]
    lines = [f"{r['symbol']} futures round trip at {b['price']:,.0f}, {b['qty']} units, today's rates (bps of notional)",
             f"  STT ({b['stt_rate'] * 100:.2f}% on the sell side)   {b['stt']:6.2f}",
             f"  Exchange charges                   {b['exchange']:6.2f}",
             f"  Brokerage                          {b['brokerage']:6.2f}",
             f"  GST, stamp duty, SEBI fee          {b['gst'] + b['stamp'] + b['sebi']:6.2f}",
             f"  Slippage, assumed {r['assumed_slippage_per_side']:g} bp each side   {b['slippage']:6.2f}",
             f"  Total                              {b['total']:6.2f}",
             f"  Fixed by law or the broker: {b['statutory'] + b['brokerage']:.2f} bps. Assumed: {b['slippage']:.2f} bps."]
    s = r["measured_spread"]
    if s:
        lines += ["", f"Measured futures spread ({s['quotes']:,} quotes): half-spread median {s['median']:.2f} bps, 90th percentile {s['p90']:.2f}.",
                  f"  With the measured median instead of the assumption, the total would be {r['measured_total']:.2f} bps,",
                  "  before any market impact. Change slippage_bps only if this holds over weeks of quotes."]
    else:
        lines += ["", "The spread has not been measured yet. `live` records the futures bid and ask every 5 minutes."]
    o = r["option_route"]
    if o:
        lines += ["", f"Same exposure through one at-the-money option ({o['strike']:.0f}, expiry {o['expiry']}, delta about 0.5):"]
        for k, name in (("CE", "Call"), ("PE", "Put")):
            x = o[k]
            lines.append(f"  {name}: charges {x['charges']:.2f} + spread {x['spread']:.2f} = {x['total']:.2f} bps of exposure")
        lines.append("  Options also lose time value while held, which this leaves out.")
    return "\n".join(lines)

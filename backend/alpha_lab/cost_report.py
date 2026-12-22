"""Where the cost per trade comes from, and how much of it is assumed rather than measured."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sqlalchemy import select

from . import costs
from .config import ResearchConfig
from .data.store import load_bars
from .config import PEER
from .data.store import DataError, load_dataset
from .db import FutureQuote, Hypothesis, OptionSnapshot, PaperPosition, now_ist
from .execution import BUCKET_MIN, CostModel, bucket, bucket_label, load_quotes, vol_regime
from .features.engine import compute


def _stats(x: pd.Series) -> dict:
    return {"n": int(len(x)), "median": float(x.median()), "p90": float(x.quantile(.9)), "p95": float(x.quantile(.95)), "mean": float(x.mean())}


def measured_spread(session, symbol: str) -> dict | None:
    """Full quoted spread (ask - bid) / mid in bps, with the half that one crossing costs."""
    q = load_quotes(session, symbol)
    if q.empty:
        return None
    full = _stats(q.spread_bps)
    return {"quotes": len(q), "sessions": int(q.ts.dt.normalize().nunique()), "from": str(q.ts.min())[:16], "to": str(q.ts.max())[:16],
            "full": full, "median": full["median"] / 2, "p90": full["p90"] / 2, "p95": full["p95"] / 2}


def spread_profile(session, symbol: str) -> dict | None:
    """Spread by time of day, around the open and close, and by volatility regime."""
    q = load_quotes(session, symbol)
    if q.empty:
        return None
    b = bucket(q.ts)
    by_time = [{"slot": bucket_label(k), **_stats(g)} for k, g in q.spread_bps.groupby(b)]
    mins = q.ts.dt.hour * 60 + q.ts.dt.minute
    part = np.where(mins < 9 * 60 + 45, "First 30 minutes", np.where(mins >= 15 * 60, "Last 30 minutes", "Rest of the day"))
    by_part = [{"part": k, **_stats(g)} for k, g in q.spread_bps.groupby(part)]
    by_regime = None
    try:
        ds = load_dataset(session, symbol, PEER[symbol], (q.ts.min() - pd.Timedelta(days=70)).to_pydatetime(), None)
        feats = compute(ds)
        cuts = feats["vol_level"].quantile([1 / 3, 2 / 3]).to_numpy()
        reg = vol_regime(feats["vol_level"].reindex(q.ts.dt.floor("5min")).set_axis(q.index), cuts)
        names = {0: "Calm", 1: "Normal", 2: "Volatile"}
        by_regime = [{"regime": names[k], **_stats(g)} for k, g in q.spread_bps.groupby(reg) if k >= 0]
    except (DataError, KeyError):
        pass
    return {"by_time": by_time, "by_part": by_part, "by_regime": by_regime,
            "note": "Sampled about twice per 5-minute bar: a proxy that can miss brief widening between samples."}


def at_signals(session, symbol: str, hypothesis_id: int | None = None) -> dict | None:
    """Spread when trades actually happen: measured on paper trades, modelled for a hypothesis's validation trades."""
    out = {}
    paper = session.execute(select(PaperPosition.entry_spread_bps, PaperPosition.exit_spread_bps).where(
        PaperPosition.status == "closed", PaperPosition.entry_spread_bps.isnot(None))).all()
    if paper:
        e = pd.Series([r[0] for r in paper]) * 2
        x = pd.Series([r[1] for r in paper if r[1] is not None]) * 2
        out["paper"] = {"entry": _stats(e), "exit": _stats(x) if len(x) else None}
    if hypothesis_id:
        h = session.get(Hypothesis, hypothesis_id)
        times = pd.DatetimeIndex((h.evidence or {}).get("trade_times") or []) if h else pd.DatetimeIndex([])
        q = load_quotes(session, symbol)
        if len(times) and not q.empty:
            bar = pd.Timedelta(minutes=5)
            entry, leave = times + bar, times + bar * (1 + h.spec["horizon"])
            med = q.spread_bps.groupby(bucket(q.ts)).median()
            look = lambda t: med.reindex(bucket(t)).to_numpy()
            out["hypothesis"] = {"id": hypothesis_id, "trades": len(times), "entry": float(np.nanmean(look(entry))),
                                 "exit": float(np.nanmean(look(leave))), "all_day": float(q.spread_bps.median()),
                                 "note": "Its validation trades predate the recorded quotes, so this uses the typical spread for each trade's time of day."}
    return out or None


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


def report(session, symbol: str, cfg: ResearchConfig | None = None, hypothesis_id: int | None = None) -> dict:
    cfg = cfg or ResearchConfig(symbol=symbol)
    bars = load_bars(session, symbol, "FUT")
    if bars.empty:
        return {"symbol": symbol, "error": "No futures bars stored."}
    price, today = float(bars.close.iloc[-1]), now_ist().date()
    b = costs.futures_breakdown(price, symbol, today, cfg.lots, cfg.slippage_bps)
    spread = measured_spread(session, symbol)
    model = CostModel.from_db(session, symbol, cfg, today)
    out = {"symbol": symbol, "breakdown": b, "assumed_slippage_per_side": cfg.slippage_bps, "impact_per_side": cfg.impact_bps,
           "measured_spread": spread, "execution": model.describe(), "min_quotes": cfg.min_quotes, "min_sessions": cfg.min_quote_sessions,
           "profile": spread_profile(session, symbol), "signals": at_signals(session, symbol, hypothesis_id),
           "option_route": option_route(session, symbol)}
    if spread:
        # Measured spread replaces the assumed slippage (which already included spread); only impact is added on top.
        out["measured_total"] = b["statutory"] + b["brokerage"] + 2 * (spread["median"] + cfg.impact_bps)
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
    lines += ["", "The assumed slippage already includes crossing the spread (half the spread plus impact, each side),",
              "so a measured spread replaces it and is never added on top of it."]
    s = r["measured_spread"]
    ex = r["execution"]
    if s:
        f = s["full"]
        lines += ["", f"Measured futures spread, (ask - bid) / mid, {s['quotes']:,} quotes over {s['sessions']} sessions ({s['from']} to {s['to']}):",
                  f"  Full spread: median {f['median']:.2f} bps, 90th percentile {f['p90']:.2f}, 95th {f['p95']:.2f}",
                  f"  One crossing (half): median {s['median']:.2f} bps, against {r['assumed_slippage_per_side']:g} bp assumed for spread and impact together",
                  f"  Round trip with the measured median plus {r['impact_per_side']:g} bp impact each side: {r['measured_total']:.2f} bps",
                  f"  Jobs use the measured spread {'now' if ex['source'] == 'measured' else 'once there are ' + str(r['min_quotes']) + ' quotes over ' + str(r['min_sessions']) + ' sessions'}."]
        p = r["profile"]
        if p:
            lines += ["", "  Full spread by time of day (bps)    median    p90   quotes"]
            lines += [f"    {x['slot']:<32}{x['median']:>7.2f}{x['p90']:>7.2f}{x['n']:>9,}" for x in p["by_time"]]
            lines += ["", "  Open and close"]
            lines += [f"    {x['part']:<32}{x['median']:>7.2f}{x['p90']:>7.2f}{x['n']:>9,}" for x in p["by_part"]]
            if p["by_regime"]:
                lines += ["", "  By volatility regime"]
                lines += [f"    {x['regime']:<32}{x['median']:>7.2f}{x['p90']:>7.2f}{x['n']:>9,}" for x in p["by_regime"]]
            lines += ["", f"  {p['note']}"]
        g = r["signals"]
        if g and g.get("paper"):
            e, x = g["paper"]["entry"], g["paper"]["exit"]
            lines += ["", f"  At paper-trade entries: median {e['median']:.2f} bps over {e['n']} trades" + (f"; at exits {x['median']:.2f}" if x else "")]
        if g and g.get("hypothesis"):
            h = g["hypothesis"]
            lines += ["", f"  Hypothesis {h['id']} ({h['trades']} validation trades): typical spread at its entry times {h['entry']:.2f} bps, "
                          f"exit times {h['exit']:.2f}, against {h['all_day']:.2f} all day.", f"  {h['note']}"]
    else:
        lines += ["", "The spread has not been measured yet. `live` records the futures bid and ask twice per 5-minute bar.",
                  f"Jobs switch to the measured spread automatically after {r['min_quotes']} quotes over {r['min_sessions']} sessions."]
    o = r["option_route"]
    if o:
        lines += ["", f"Same exposure through one at-the-money option ({o['strike']:.0f}, expiry {o['expiry']}, delta about 0.5):"]
        for k, name in (("CE", "Call"), ("PE", "Put")):
            x = o[k]
            lines.append(f"  {name}: charges {x['charges']:.2f} + spread {x['spread']:.2f} = {x['total']:.2f} bps of exposure")
        lines.append("  Options also lose time value while held, which this leaves out.")
    return "\n".join(lines)

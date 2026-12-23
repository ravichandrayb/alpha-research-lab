"""Registered hypotheses: a few ideas written down with their reasons before any result is seen.

Discovery searches thousands of rules and so needs overwhelming evidence for any one of them.
Here each idea is stated in advance, with an economic reason for why someone would keep paying
for it, and with every setting fixed. Nothing is fitted or tuned, so a handful of ideas needs
only ordinary evidence, and each one is tested once.

The rules:
  * Settings are frozen at registration. Different settings are a new registration, and every
    registration ever made for a symbol counts in the false-discovery correction for good.
  * The development and holdout periods are fixed at registration, so later data never shifts them.
  * Development: discovery plus validation sessions. Nothing is learned there, only judged.
  * The holdout is opened once, and only for an idea that passes on development. The look is
    recorded with every other holdout look and raises the bar for all later ones.
  * Forward data, from after registration, is reported separately. It is the strictest test,
    because no research of any kind could have seen it.
  * Costs are never lowered to help an idea pass. Invalid or stale prices mean no trade.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import time

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from sqlalchemy import func, select

from . import costs
from .config import ResearchConfig
from .data.options import black76, implied_vol, mid_price, years_to_expiry
from .data.store import load_bars, load_option_bars, load_snapshots
from .db import HoldoutLook, Registration, now_ist
from .features.engine import WARMUP_SESSIONS
from .validation.splits import main_split, sessions_of
from .validation.stats import benjamini_hochberg, daily_t

BLOCKS = 5
# Files with only traded prices (no bid or ask): fill at the last trade less or plus an assumed
# half-spread, at least ₹0.10 or 0.5% of the price. Such trades are counted and labelled.
ASSUMED_HALF = (0.10, 0.005)


@dataclass(frozen=True)
class Definition:
    key: str
    title: str
    reason: str
    data: str                  # futures or options
    unit: str
    params: dict
    fn: object
    target: float              # the smallest net edge worth having, in `unit`, stated in advance; used for power
    periods: dict | None = None  # fixed test dates instead of the usual split, e.g. to exclude the sample an idea came from


@dataclass
class Data:
    symbol: str
    fut: pd.DataFrame
    spot: pd.DataFrame
    snaps: pd.DataFrame
    cost_rt: float             # futures round trip at the current assumption, bps of notional (recomputed per trade date)
    slippage: float
    minute: pd.DataFrame = None  # 1-minute bars (futures, or the index standing in for them), for 3-minute research
    minute_kind: str = ""
    option_bars: pd.DataFrame = None  # 1-minute option OHLC, nearest expiry near the money


# ---------------------------------------------------------------- the hypotheses
def daily_trend(D: Data, p: dict) -> pd.DataFrame:
    """Long after the index rose over the past `lookback` sessions, short after it fell; held
    close to close in the near future. Costs are charged when the position changes and at rolls."""
    fc = D.fut.groupby(D.fut.index.normalize()).agg(close=("close", "last"), expiry=("expiry", "last"))
    sc = D.spot.close.groupby(D.spot.index.normalize()).last().reindex(fc.index)
    sig = np.sign(sc / sc.shift(p["lookback"]) - 1).fillna(0.0).to_numpy()
    rows, prev = [], 0.0
    for i in range(1, len(fc)):
        held = sig[i - 1]                                    # decided at yesterday's close
        roll = fc.expiry.iloc[i] != fc.expiry.iloc[i - 1]
        ret = (sc.iloc[i] / sc.iloc[i - 1] - 1) if roll else (fc.close.iloc[i] / fc.close.iloc[i - 1] - 1)
        if not np.isfinite(ret):
            prev = 0.0
            continue
        rt = costs.futures_cost_bps(float(fc.close.iloc[i - 1]), D.symbol, fc.index[i - 1].date(), slippage_bps=D.slippage)
        sides = abs(held - prev) + (2 if roll and held != 0 else 0)
        if held != 0 or sides:
            rows.append({"day": fc.index[i - 1], "end": fc.index[i], "gross": held * ret * 1e4, "cost": sides * rt / 2,
                         "position": int(held), "roll": bool(roll)})
        prev = held
    return _finish(rows)


def gap_fade(D: Data, p: dict) -> pd.DataFrame:
    """After an unusually large overnight gap, trade against it from the second bar to late morning."""
    rows = []
    days = D.fut.index.normalize()
    groups = list(D.fut.groupby(days))
    gaps = []
    for (d0, g0), (d1, g1) in zip(groups[:-1], groups[1:]):
        same = g0.expiry.iloc[-1] == g1.expiry.iloc[0]
        gap = math.log(g1.open.iloc[0] / g0.close.iloc[-1]) * 1e4 if same else np.nan
        past = np.array([x for x in gaps[-p["window"]:] if np.isfinite(x)])
        gaps.append(gap)
        if not same or len(past) < p["window"] // 2 or not np.isfinite(gap) or abs(gap) <= p["gap_sd"] * past.std(ddof=1):
            continue
        exit_ = g1[g1.index.time <= time.fromisoformat(p["exit"])]
        if len(g1) < 3 or len(exit_) < 2:
            continue
        entry, out = float(g1.open.iloc[1]), float(exit_.close.iloc[-1])
        side = -np.sign(gap)
        rt = costs.futures_cost_bps(entry, D.symbol, d1.date(), slippage_bps=D.slippage)
        rows.append({"day": d1, "end": d1, "gross": side * (out / entry - 1) * 1e4, "cost": rt, "gap_bps": gap, "position": int(side)})
    return _finish(rows)


def _prepared(D: Data, spread_mult: float = 1.0):
    """Usable option prices, split by day once and kept on `D`, so that no step re-scans every quote.
    Without bid and ask, prices are the last trade less or plus the assumed half-spread."""
    cache = D.__dict__.setdefault("_prep", {})
    key = (id(D.snaps), spread_mult)                          # replacing D.snaps invalidates it
    if key in cache:
        return cache[key]
    S = D.snaps
    quoted = S.bid.gt(0) & S.ask.gt(0) & S.ask.ge(S.bid)
    traded = ~quoted & S.ltp.gt(0) & S.bid.isna() & S.ask.isna()
    half = np.maximum(ASSUMED_HALF[0], ASSUMED_HALF[1] * S.ltp)
    S = S.assign(assumed=traded, bid=S.bid.where(quoted, S.ltp - half), ask=S.ask.where(quoted, S.ltp + half))
    S = S[quoted | traded]                                    # no usable price, no trade
    if spread_mult != 1.0:
        mid0 = (S.bid + S.ask) / 2
        S = S.assign(bid=mid0 - (mid0 - S.bid) * spread_mult, ask=mid0 + (S.ask - mid0) * spread_mult)
    S = S.assign(d=S.ts.dt.normalize(), exp=pd.to_datetime(S.expiry))
    byday = {d: g for d, g in S.groupby("d", sort=True)}
    cache[key] = (S, byday)
    return cache[key]


def premium_sell(D: Data, p: dict, spread_mult: float = 1.0) -> pd.DataFrame:
    """Iron condor on the nearest expiry, entered `sessions_before` weekdays before it. Short
    strikes one expected move (the at-the-money straddle) from the forward, long wings one more
    expected move out. Sold at the bid, bought at the ask, held to expiry, settled on the index's
    average over the last half hour. Returned as bps of the most the trade can lose.
    `spread_mult` widens every bid-ask spread around its mid, for cost sensitivity only."""
    if D.snaps.empty:
        return _finish([])
    S, byday = _prepared(D, spread_mult)
    day_close = spot.groupby(spot.index.normalize()).last() if (spot := D.spot.close) is not None else None
    spot = D.spot.close
    late = spot[spot.index.time >= time(15, 0)]
    settle = late.groupby(late.index.normalize()).mean()
    rows, skip = [], {}
    no = lambda why: skip.__setitem__(why, skip.get(why, 0) + 1)
    start = time.fromisoformat(p["entry"])
    for day, g in byday.items():
        exps = sorted(e for e in g.expiry.unique() if pd.Timestamp(e) >= day)
        if not exps:
            continue
        exp = pd.Timestamp(exps[0])
        if np.busday_count(day.date(), exp.date()) != p["sessions_before"]:
            continue
        g = g[(g.expiry == exps[0]) & (g.ts.dt.time >= start)]
        if g.empty or (g.ts.iloc[0] - day.replace(hour=start.hour, minute=start.minute)) > pd.Timedelta(minutes=20):
            no("No chain quote near the entry time")
            continue                                          # stale: no chain near the planned entry time
        snap = g[g.ts == g.ts.iloc[0]].assign(mid=lambda x: (x.bid + x.ask) / 2, assumed=lambda x: x.assumed.astype(float))
        c = snap.pivot_table(index="strike", columns="right", values=["bid", "ask", "mid", "assumed"])
        if exp not in settle.index:
            x_par = _parity_settle(byday, exp)
            if x_par is None:
                no("Expiry not settled yet, or no index prices on expiry day")
                continue
            settle.loc[exp] = x_par
        if ("mid", "CE") not in c or ("mid", "PE") not in c:
            no("Calls or puts missing")
            continue
        both = c.dropna()
        if both.empty:
            continue
        k0 = both.index[np.argmin(np.abs(both[("mid", "CE")] - both[("mid", "PE")]).to_numpy())]
        fwd = k0 + both.loc[k0, ("mid", "CE")] - both.loc[k0, ("mid", "PE")]
        iv0 = _atm_iv(both, k0, fwd, g.ts.iloc[0], exp)
        if p.get("iv_min") is not None and (iv0 is None or iv0 < p["iv_min"]):
            no(f"At-the-money implied volatility below {p['iv_min']:.0%}")
            continue
        em = p["short_em"] * (both.loc[k0, ("mid", "CE")] + both.loc[k0, ("mid", "PE")])
        calls, puts = c[("bid", "CE")].dropna().index, c[("bid", "PE")].dropna().index
        pick = lambda ks, at_least=None, at_most=None: (min((k for k in ks if k >= at_least), default=None) if at_least is not None
                                                        else max((k for k in ks if k <= at_most), default=None))
        sc = pick(calls, at_least=fwd + em)
        sp = pick(puts, at_most=fwd - em)
        wing = p["wing_em"] * em
        lc = pick(calls, at_least=(sc or np.inf) + wing) if sc else None
        lp = pick(puts, at_most=(sp or -np.inf) - wing) if sp else None
        if None in (sc, sp, lc, lp):
            no("The chain does not reach the short strikes or wings")
            continue                                          # the chain does not reach far enough
        q = lambda f, k, r: float(c.loc[k, (f, r)])
        credit = q("bid", sc, "CE") + q("bid", sp, "PE") - q("ask", lc, "CE") - q("ask", lp, "PE")
        credit_mid = q("mid", sc, "CE") + q("mid", sp, "PE") - q("mid", lc, "CE") - q("mid", lp, "PE")
        width = max(lc - sc, sp - lp)
        risk = width - credit
        if credit <= 0 or risk <= 0:
            no("No credit after the bid-ask spread")
            continue
        x = float(settle[exp])
        pay = max(x - sc, 0) - max(x - lc, 0) + max(sp - x, 0) - max(lp - x, 0)
        qty = costs.lot_size_for_expiry(D.symbol, exp.date())
        legs = [(q("bid", sc, "CE"), "SELL"), (q("bid", sp, "PE"), "SELL"), (q("ask", lc, "CE"), "BUY"), (q("ask", lp, "PE"), "BUY")]
        parts: dict = {}
        for pr, side in legs:                                  # one lot per order: the cautious case for fixed brokerage
            for k, v in costs.option_order_breakdown(pr, qty, side, day.date()).items():
                parts[k] = parts.get(k, 0.0) + v
        # Long legs that finish in the money are exercised: STT on their intrinsic value, paid by the holder.
        parts["exercise_stt"] = costs.STT_EXERCISE * qty * (max(x - lc, 0) + max(lp - x, 0))
        charges = sum(parts.values())
        gross = (credit_mid - pay) / risk * 1e4
        net = (credit - pay - charges / qty) / risk * 1e4
        assumed = any(float(c.loc[k, ("assumed", r)]) > 0 for k, r in ((sc, "CE"), (sp, "PE"), (lc, "CE"), (lp, "PE")))
        row = {"day": day, "end": exp, "gross": gross, "cost": gross - net, "credit": credit, "width": width, "assumed_spread": assumed,
               "short_call": sc, "short_put": sp, "long_call": lc, "long_put": lp, "settle": x, "position": -1,
               "entry_ts": g.ts.iloc[0], "fwd": float(fwd), "em": float(em / p["short_em"]), "credit_mid": credit_mid, "risk": risk,
               "payout": pay, "qty": qty, "spread_rs": (credit_mid - credit) * qty,
               **{f"{k}_rs": v for k, v in parts.items()}}
        row.update(_greeks(g.ts.iloc[0], exp, fwd, [(sc, "CE", -1, q("mid", sc, "CE")), (lc, "CE", 1, q("mid", lc, "CE")),
                                                    (sp, "PE", -1, q("mid", sp, "PE")), (lp, "PE", 1, q("mid", lp, "PE"))], qty))
        row["iv_entry"] = iv0
        row["iv_next"] = _iv_next(byday, day, exp)
        prev = day_close[day_close.index < day]
        row["trend_before"] = float(prev.iloc[-1] / prev.iloc[-6] - 1) if len(prev) >= 6 else None
        rows.append(row)
    out = _finish(rows)
    if len(out) and p.get("iv_min") is not None:
        # Volatility episodes: qualifying entries less than 22 days apart belong to the same episode.
        gap = pd.DatetimeIndex(out.day).to_series().diff().dt.days.fillna(999).to_numpy()
        out["episode"] = np.cumsum(gap >= 22)
    out.attrs["skipped"] = skip
    return out


def _parity_settle(byday, exp):
    """Index level on expiry day from the options themselves (put-call parity on the expiring series,
    median over snapshots from 15:00), for history where index bars are not stored."""
    d = pd.Timestamp(exp)
    x = byday.get(d)
    if x is None:
        return None
    x = x[(x.ts.dt.time >= time(15, 0)) & (x.exp == d)]
    if x.empty:
        return None
    w = x.assign(mid=(x.bid + x.ask) / 2).pivot_table(index=["ts", "strike"], columns="right", values="mid").dropna()
    if w.empty or "CE" not in w or "PE" not in w:
        return None
    w = w.assign(d=(w.CE - w.PE).abs(), f=w.index.get_level_values("strike") + w.CE - w.PE).reset_index()
    return float(w.sort_values("d").drop_duplicates("ts").f.median())


def put_spread(D: Data, p: dict) -> pd.DataFrame:
    """Put credit spread held to expiry. Entered at the first chain snapshot at or after `entry` on the first
    session after an expiry of the chosen cycle (weekly: any expiry; monthly: the last expiry of a month),
    on that cycle's next expiry. Short put one expected move (the at-the-money straddle) below the forward,
    long put one more expected move below. Sold at the bid, bought at the ask; one lot per order. Returned
    as bps of the most the trade can lose."""
    if D.snaps.empty:
        return _finish([])
    S, byday = _prepared(D)
    spot = D.spot.close
    late = spot[spot.index.time >= time(15, 0)]
    settle = late.groupby(late.index.normalize()).mean()
    allexp = pd.Series(sorted(S.exp.unique()))
    cycle = allexp if p["cycle"] == "weekly" else allexp.groupby(allexp.dt.to_period("M")).max().reset_index(drop=True)
    cycle = cycle.sort_values().to_numpy()
    days = np.array(list(byday))
    start = time.fromisoformat(p["entry"])
    rows, skip = [], {}
    no = lambda why: skip.__setitem__(why, skip.get(why, 0) + 1)
    for prev, nxt in zip(cycle[:-1], cycle[1:]):
        after = days[days > prev]
        if not len(after):
            continue
        day = pd.Timestamp(after[0])
        if day >= pd.Timestamp(nxt):
            continue
        exp = pd.Timestamp(nxt)
        g = byday[day]
        g = g[(g.exp == exp) & (g.ts.dt.time >= start)]
        if g.empty or (g.ts.iloc[0] - day.replace(hour=start.hour, minute=start.minute)) > pd.Timedelta(minutes=20):
            no("No chain quote near the entry time")
            continue
        snap = g[g.ts == g.ts.iloc[0]].assign(mid=lambda x: (x.bid + x.ask) / 2, assumed=lambda x: x.assumed.astype(float))
        c = snap.pivot_table(index="strike", columns="right", values=["bid", "ask", "mid", "assumed"])
        if ("mid", "CE") not in c or ("mid", "PE") not in c:
            no("Calls or puts missing")
            continue
        both = c.dropna()
        if both.empty:
            no("Calls or puts missing")
            continue
        if exp not in settle.index:
            x_par = _parity_settle(byday, exp)
            if x_par is None:
                no("Expiry not settled yet, or no index prices on expiry day")
                continue
            settle.loc[exp] = x_par
        k0 = both.index[np.argmin(np.abs(both[("mid", "CE")] - both[("mid", "PE")]).to_numpy())]
        fwd = k0 + both.loc[k0, ("mid", "CE")] - both.loc[k0, ("mid", "PE")]
        em = both.loc[k0, ("mid", "CE")] + both.loc[k0, ("mid", "PE")]
        puts = c[("bid", "PE")].dropna().index
        sp = max((k for k in puts if k <= fwd - p["short_em"] * em), default=None)
        lp = max((k for k in puts if sp is not None and k <= sp - p["wing_em"] * em), default=None)
        if sp is None or lp is None:
            no("The chain does not reach the short strike or wing")
            continue
        q = lambda f, k: float(c.loc[k, (f, "PE")])
        credit, credit_mid = q("bid", sp) - q("ask", lp), q("mid", sp) - q("mid", lp)
        width = sp - lp
        risk = width - credit
        if credit <= 0 or risk <= 0:
            no("No credit after the bid-ask spread")
            continue
        x = float(settle[exp])
        pay = max(sp - x, 0) - max(lp - x, 0)
        qty = costs.lot_size_for_expiry(D.symbol, exp.date())
        parts: dict = {}
        for pr, side in ((q("bid", sp), "SELL"), (q("ask", lp), "BUY")):
            for k, v in costs.option_order_breakdown(pr, qty, side, day.date()).items():
                parts[k] = parts.get(k, 0.0) + v
        parts["exercise_stt"] = costs.STT_EXERCISE * qty * max(lp - x, 0)
        charges = sum(parts.values())
        gross = (credit_mid - pay) / risk * 1e4
        net = (credit - pay - charges / qty) / risk * 1e4
        rows.append({"day": day, "end": exp, "gross": gross, "cost": gross - net, "credit": credit, "width": width,
                     "assumed_spread": bool(float(c.loc[sp, ("assumed", "PE")]) > 0 or float(c.loc[lp, ("assumed", "PE")]) > 0),
                     "short_put": sp, "long_put": lp, "settle": x, "position": -1, "entry_ts": g.ts.iloc[0], "fwd": float(fwd),
                     "em": float(em), "credit_mid": credit_mid, "risk": risk, "payout": pay, "qty": qty,
                     "spread_rs": (credit_mid - credit) * qty, **{f"{k}_rs": v for k, v in parts.items()},
                     "iv_entry": _atm_iv(both, k0, fwd, g.ts.iloc[0], exp), "sp_mid": q("mid", sp), "lp_mid": q("mid", lp)})
    out = _finish(rows)
    out.attrs["skipped"] = skip
    return out


def _tyears(ts, exp):
    return float(years_to_expiry(pd.Series([ts]), pd.Series([exp])).iloc[0])


def _greeks(ts, exp, fwd, legs, qty) -> dict:
    """Position theta (per calendar day), vega (per volatility point) and the cost of a 1% move either
    way, in rupees per lot, from Black-76 with each leg's own implied volatility. Long is +1, short -1."""
    t = _tyears(ts, exp)
    if t <= 0:
        return {}
    k = np.array([l[0] for l in legs], float)
    call = np.array([l[1] == "CE" for l in legs])
    sign = np.array([l[2] for l in legs], float)
    iv = implied_vol(np.array([l[3] for l in legs], float), fwd, k, t, call)
    if np.isnan(iv).any():
        return {"theta_day": None, "vega_pt": None, "move_1pct": None}
    V = lambda F=fwd, tt=t, vol=iv: float((sign * black76(F, k, tt, vol, call)).sum()) * qty
    v0 = V()
    return {"theta_day": V(tt=max(t - 1 / 365, 1e-9)) - v0, "vega_pt": V(vol=iv + .01) - v0,
            "move_1pct": (V(F=fwd * 1.01) + V(F=fwd * .99)) / 2 - v0}


def _atm_iv(chain, k0, fwd, ts, exp):
    t = _tyears(ts, exp)
    ivs = implied_vol(np.array([chain.loc[k0, ("mid", "CE")], chain.loc[k0, ("mid", "PE")]]), fwd, k0, t, np.array([True, False]))
    return float(np.nanmean(ivs)) if not np.isnan(ivs).all() else None


def _iv_next(byday, day, exp):
    """At-the-money implied volatility at the last snapshot of the session after entry, same expiry."""
    exp = pd.Timestamp(exp)
    later = None
    for d, g in byday.items():
        if day < d < exp:
            g = g[g.exp == exp]
            if len(g):
                later = g
                break
        elif d >= exp:
            break
    if later is None:
        return None
    snap = later[later.ts == later.ts.max()]
    c = snap.assign(mid=(snap.bid + snap.ask) / 2).pivot_table(index="strike", columns="right", values="mid").dropna()
    if c.empty or "CE" not in c or "PE" not in c:
        return None
    k0 = (c.CE - c.PE).abs().idxmin()
    fwd = k0 + c.loc[k0, "CE"] - c.loc[k0, "PE"]
    ch = pd.DataFrame({("mid", "CE"): c.CE, ("mid", "PE"): c.PE})
    return _atm_iv(ch, k0, fwd, snap.ts.iloc[0], exp)


def three_minute(m: pd.DataFrame) -> pd.DataFrame:
    """3-minute candles from 1-minute bars, aligned to 09:15, within each session."""
    g = m.groupby([m.index.normalize(), m.index.floor("3min")])
    b = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
    b.index = b.index.get_level_values(1)
    if "expiry" in m:
        b["expiry"] = g.expiry.last().to_numpy()
    return b


def angle_momentum(D: Data, p: dict) -> pd.DataFrame:
    """Follow a steep move. On 3-minute candles, a swing high or low is a bar whose high (low) is the highest
    (lowest) of the `swing` bars either side; it is known only `swing` bars later. At each close from
    `first` to `last`, the move from the latest known swing point in the same session is measured as
    points per candle divided by ATR(14) (true range, Wilder), so the angle is atan(that) in degrees, and
    1 ATR per candle is 45 degrees. A move of `min_bars` to `max_bars` candles from a swing low at
    `angle` degrees or more is bought; from a swing high at -`angle` or less, sold. Entry at the next
    candle's open; exit after `hold` candles at the close, at a stop `stop_atr` ATRs away, or at the
    `flat` candle's close. One position at a time. Returns bps of futures notional per trade."""
    m = D.minute
    if m is None or m.empty:
        return _finish([])
    b = three_minute(m)
    if b.empty:
        return _finish([])
    day = b.index.normalize()
    h, l, c, o = b.high.to_numpy(), b.low.to_numpy(), b.close.to_numpy(), b.open.to_numpy()
    prev_c = pd.Series(c).groupby(day).shift().to_numpy()
    tr = np.nanmax(np.c_[h - l, np.abs(h - prev_c), np.abs(l - prev_c)], axis=1)
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    n, w = len(b), p["swing"]
    hi = pd.Series(h).rolling(2 * w + 1, center=True).max().to_numpy() == h
    lo = pd.Series(l).rolling(2 * w + 1, center=True).min().to_numpy() == l
    t_of = b.index.time
    first, last, flat = (time.fromisoformat(p[k]) for k in ("first", "last", "flat"))
    rows, i = [], 0
    swing_hi = swing_lo = None              # (index, price) of the latest swing known at the current bar
    dnum = day.to_numpy()
    while i < n - 1:
        j = i - w                            # a swing at bar j is confirmed at bar i
        if j >= 0 and dnum[j] == dnum[i]:
            if hi[j]:
                swing_hi = (j, h[j])
            if lo[j]:
                swing_lo = (j, l[j])
        if swing_hi and dnum[swing_hi[0]] != dnum[i]:
            swing_hi = None
        if swing_lo and dnum[swing_lo[0]] != dnum[i]:
            swing_lo = None
        side = None
        if first <= t_of[i] <= last and atr[i] > 0:
            for sw, sgn in ((swing_lo, 1), (swing_hi, -1)):
                if sw is None:
                    continue
                bars = i - sw[0]
                if p["min_bars"] <= bars <= p["max_bars"]:
                    ang = math.degrees(math.atan((c[i] - sw[1]) / bars / atr[i]))
                    if sgn * ang >= p["angle"]:
                        if side is None or (sw[0] > (swing_lo if side == 1 else swing_hi)[0]):
                            side, angle_now = sgn, ang
        if side is None or dnum[i + 1] != dnum[i]:
            i += 1
            continue
        k = i + 1                            # enter at the next candle's open
        entry, stop = o[k], o[k] - side * p["stop_atr"] * atr[i]
        exit_px, why, e = None, "time", k
        while True:
            if (side == 1 and l[e] <= stop) or (side == -1 and h[e] >= stop):
                exit_px, why = (min(o[e], stop) if side == 1 else max(o[e], stop)) if e > k else stop, "stop"
                break
            if e - k + 1 >= p["hold"] or t_of[e] >= flat or e + 1 >= n or dnum[e + 1] != dnum[e]:
                exit_px, why = c[e], ("time" if e - k + 1 >= p["hold"] else "session end")
                break
            e += 1
        rt = costs.futures_cost_bps(float(entry), D.symbol, b.index[k].date(), slippage_bps=D.slippage)
        rows.append({"day": b.index[k].normalize(), "end": b.index[e].normalize(), "gross": side * (exit_px / entry - 1) * 1e4,
                     "cost": rt, "position": side, "angle": angle_now, "entry_ts": b.index[k], "exit_ts": b.index[e], "why": why})
        i = e + 1                            # flat again after the exit candle
    out = _finish(rows)
    out.attrs["skipped"] = {}
    return out


def angle_signals(m: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Every candle whose close completes a qualifying move (the angle rule's entry condition), tracking
    swings through every candle. Entry would be at the next candle's open. No position logic here."""
    b = three_minute(m)
    if len(b) < 2:
        return pd.DataFrame(columns=["entry_ts", "side", "angle", "price"])
    day = b.index.normalize()
    h, l, c, o = b.high.to_numpy(), b.low.to_numpy(), b.close.to_numpy(), b.open.to_numpy()
    prev_c = pd.Series(c).groupby(day).shift().to_numpy()
    tr = np.nanmax(np.c_[h - l, np.abs(h - prev_c), np.abs(l - prev_c)], axis=1)
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    w = p["swing"]
    hi = pd.Series(h).rolling(2 * w + 1, center=True).max().to_numpy() == h
    lo = pd.Series(l).rolling(2 * w + 1, center=True).min().to_numpy() == l
    t_of, dnum = b.index.time, day.to_numpy()
    first, last = time.fromisoformat(p["first"]), time.fromisoformat(p["last"])
    out, swing_hi, swing_lo = [], None, None
    for i in range(len(b) - 1):
        j = i - w
        if j >= 0 and dnum[j] == dnum[i]:
            if hi[j]:
                swing_hi = (j, h[j])
            if lo[j]:
                swing_lo = (j, l[j])
        if swing_hi and dnum[swing_hi[0]] != dnum[i]:
            swing_hi = None
        if swing_lo and dnum[swing_lo[0]] != dnum[i]:
            swing_lo = None
        if not (first <= t_of[i] <= last and atr[i] > 0) or dnum[i + 1] != dnum[i]:
            continue
        best = None
        for sw, sgn in ((swing_lo, 1), (swing_hi, -1)):
            if sw is None or not (p["min_bars"] <= i - sw[0] <= p["max_bars"]):
                continue
            ang = math.degrees(math.atan((c[i] - sw[1]) / (i - sw[0]) / atr[i]))
            if sgn * ang >= p["angle"] and (best is None or sw[0] > best[2]):
                best = (sgn, ang, sw[0])
        if best:
            out.append({"entry_ts": b.index[i + 1], "side": best[0], "angle": best[1], "price": float(o[i + 1])})
    return pd.DataFrame(out)


def angle_option(D: Data, p: dict) -> pd.DataFrame:
    """The angle rule traded by buying the at-the-money option (see option_trades)."""
    if D.minute is None or D.minute.empty:
        return _finish([])
    return option_trades(D, angle_signals(D.minute, p), p)


def _rma(x, n):
    return x.ewm(alpha=1 / n, adjust=False).mean()


def _indicators(b: pd.DataFrame, st_len: int, st_mult: float, bb_sd: float) -> pd.DataFrame:
    """Bollinger (20, bb_sd), RSI(14), ADX(14), raw stochastic %K(14) (Williams %R + 100), Supertrend
    (st_len, st_mult), and classic pivots from the previous session's high, low and close."""
    c, h, l = b.close, b.high, b.low
    sma, sd = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    d = c.diff()
    rsi = 100 - 100 / (1 + _rma(d.clip(lower=0), 14) / _rma((-d).clip(lower=0), 14))
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), b.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), b.index)
    a14 = _rma(tr, 14)
    pdi, mdi = 100 * _rma(pdm, 14) / a14, 100 * _rma(mdm, 14) / a14
    adx = _rma(100 * (pdi - mdi).abs() / (pdi + mdi), 14)
    k = 100 * (c - l.rolling(14).min()) / (h.rolling(14).max() - l.rolling(14).min())
    atr = _rma(tr, st_len).to_numpy()
    hl2 = ((h + l) / 2).to_numpy()
    ub, lb, cc = hl2 + st_mult * atr, hl2 - st_mult * atr, c.to_numpy()
    fu, fl, dirn = ub.copy(), lb.copy(), np.ones(len(b))
    for i in range(1, len(b)):
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or cc[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or cc[i - 1] < fl[i - 1]) else fl[i - 1]
        dirn[i] = 1 if cc[i] > fu[i - 1] else (-1 if cc[i] < fl[i - 1] else dirn[i - 1])
    day = b.index.normalize()
    daily = b.groupby(day).agg(H=("high", "max"), L=("low", "min"), C=("close", "last")).shift()
    piv = (daily.H + daily.L + daily.C) / 3
    r1, s1 = (2 * piv - daily.L).reindex(day).to_numpy(), (2 * piv - daily.H).reindex(day).to_numpy()
    return pd.DataFrame({"bbu": sma + bb_sd * sd, "bbl": sma - bb_sd * sd, "rsi": rsi, "adx": adx, "k": k,
                         "st_up": dirn > 0, "r1": r1, "s1": s1}, index=b.index)


def _next_open(b: pd.DataFrame, when) -> pd.DataFrame:
    """Signals decided at candle closes `when`, entered at the next candle's open in the same session."""
    day = b.index.normalize()
    nxt = pd.Series(b.index, index=b.index).shift(-1)
    same = pd.Series(day, index=b.index).shift(-1) == day
    ok = when & same.to_numpy()
    return pd.DataFrame({"entry_ts": nxt[ok].to_numpy(), "price": b.open.shift(-1)[ok].to_numpy()})


def podcast_signals(m: pd.DataFrame, p: dict) -> pd.DataFrame:
    """The podcast's setups on 3-minute futures candles, judged at each close. Call: close above the upper
    Bollinger band (20, 3.5) and above R1, Supertrend (10, 3) up, RSI above 75, Williams %R above -10.
    Put: close below the lower band (20, 2) and below S1, Supertrend (10, 4) down, RSI below 25, ADX below 30,
    after 09:20. Entries until 15:00."""
    b = three_minute(m)
    t = b.index.time
    late = np.array([x <= time(15, 0) for x in t])
    if p["side"] == "call":
        x = _indicators(b, 10, 3.0, 3.5)
        when = ((b.close > x.bbu) & (b.close > x.r1) & x.st_up & (x.rsi > 75) & (x.k > 90)).to_numpy() & late
        out = _next_open(b, when).assign(side=1)
    else:
        x = _indicators(b, 10, 4.0, 2.0)
        after = np.array([v >= time(9, 20) for v in t])
        when = ((b.close < x.bbl) & (b.close < x.s1) & ~x.st_up & (x.rsi < 25) & (x.adx < 30)).to_numpy() & late & after
        out = _next_open(b, when).assign(side=-1)
    return out


def gap_signals(m: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Against an unusually large opening gap (beyond `gap_sd` standard deviations of the past `window`
    gaps, same contract): a put after a gap up, a call after a gap down, entered at the 09:18 candle's open."""
    b = three_minute(m)
    day = b.index.normalize()
    g = b.groupby(day)
    first, last = g.open.first(), g.close.last()
    exp_first = g.expiry.first() if "expiry" in b else pd.Series(0, index=first.index)
    exp_last = g.expiry.last() if "expiry" in b else pd.Series(0, index=first.index)
    gap = np.log(first / last.shift()) * 1e4
    gap[exp_first != exp_last.shift()] = np.nan
    rows = []
    for i, d in enumerate(first.index):
        past = gap.iloc[max(0, i - p["window"]):i].dropna()
        x = gap.iloc[i]
        if len(past) < p["window"] // 2 or not np.isfinite(x) or abs(x) <= p["gap_sd"] * past.std(ddof=1):
            continue
        k = b.index[(day == d)]
        if len(k) > 1:
            rows.append({"entry_ts": k[1], "price": float(b.open.loc[k[1]]), "side": -int(np.sign(x))})
    return pd.DataFrame(rows)


def trend_signals(m: pd.DataFrame, p: dict) -> pd.DataFrame:
    """In the direction of the last `lookback` sessions' move (closes up to the previous session), every day
    at the 09:18 candle's open."""
    b = three_minute(m)
    day = b.index.normalize()
    close = b.groupby(day).close.last()
    sig = np.sign(close / close.shift(p["lookback"]) - 1).shift()
    rows = []
    for d, s_ in sig.dropna().items():
        if s_ == 0:
            continue
        k = b.index[day == d]
        if len(k) > 1:
            rows.append({"entry_ts": k[1], "price": float(b.open.loc[k[1]]), "side": int(s_)})
    return pd.DataFrame(rows)


SIGNALS = {"angle": angle_signals, "podcast": podcast_signals, "gap": gap_signals, "trend": trend_signals}


def signal_option(D: Data, p: dict) -> pd.DataFrame:
    """Any registered signal traded by buying the at-the-money option (see option_trades)."""
    if D.minute is None or D.minute.empty:
        return _finish([])
    return option_trades(D, SIGNALS[p["signal"]](D.minute, p), p)


def option_trades(D: Data, sig: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Buy the at-the-money option of the nearest expiry on each signal: a call for side +1, a put for -1.
    At the money is the strike where call and put cost the same at that minute. Bought at the option's
    first 1-minute bar at the signal's entry time, then watched minute by minute: out at +`target` premium
    points or -`stop` points, whichever its high or low reaches first (both in one minute counts as the
    stop), or at the last bar before `flat`. Fills pay the assumed half-spread each way; one lot per
    order; one position at a time. Results in rupees per lot."""
    O = D.option_bars
    if O is None or O.empty or sig is None or sig.empty:
        return _finish([])
    sig = sig.sort_values("entry_ts").reset_index(drop=True)
    O = O.assign(d=O.ts.dt.normalize(), exp=pd.to_datetime(O.expiry))
    byday = {d: g for d, g in O.groupby("d")}
    flat = time.fromisoformat(p["flat"])
    rows, skip, busy_until = [], {}, pd.Timestamp.min
    no = lambda why: skip.__setitem__(why, skip.get(why, 0) + 1)
    for x in sig.itertuples():
        t0 = x.entry_ts
        if t0 <= busy_until:
            continue
        g = byday.get(t0.normalize())
        if g is None:
            no("No option bars that day")
            continue
        exp = g.exp[g.exp >= t0.normalize()].min()
        now = g[(g.exp == exp) & (g.ts >= t0) & (g.ts <= t0 + pd.Timedelta(minutes=2))]
        w = now.pivot_table(index="strike", columns="right", values="open", aggfunc="first").dropna() if len(now) else now
        if len(w) == 0 or "CE" not in w or "PE" not in w:
            no("No call and put prices at entry to find the at-the-money strike")
            continue
        k = float((w.CE - w.PE).abs().idxmin())          # at the money: where call and put cost the same
        right = "CE" if x.side == 1 else "PE"
        c = g[(g.exp == exp) & (g.strike == k) & (g.right == right) & (g.ts >= t0)].sort_values("ts")
        c = c[c.ts.dt.time < flat]
        if c.empty or (c.ts.iloc[0] - t0) > pd.Timedelta(minutes=2):
            no("No trade in the at-the-money option at entry")
            continue
        px0 = float(c.open.iloc[0])
        tgt, stp = px0 + p["target"], px0 - p["stop"]
        out, why = None, "session end"
        for r in c.itertuples():
            if r.low <= stp:
                out, why = (min(r.open, stp) if r.Index != c.index[0] else stp), "stop"
                break
            if r.high >= tgt:
                out, why = (max(r.open, tgt) if r.Index != c.index[0] else tgt), "target"
                break
        if out is None:
            out, end = float(c.close.iloc[-1]), c.ts.iloc[-1]
        else:
            end = r.ts
        out = max(out, 0.05)
        qty = costs.lot_size_for_expiry(D.symbol, exp.date())
        h_in, h_out = max(ASSUMED_HALF[0], ASSUMED_HALF[1] * px0), max(ASSUMED_HALF[0], ASSUMED_HALF[1] * out)
        parts: dict = {}
        for pr, side in ((px0 + h_in, "BUY"), (out - h_out, "SELL")):
            for kk, v in costs.option_order_breakdown(pr, qty, side, t0.date()).items():
                parts[kk] = parts.get(kk, 0.0) + v
        charges = sum(parts.values())
        gross = (out - px0) * qty
        net = (out - h_out - px0 - h_in) * qty - charges
        rows.append({"day": t0.normalize(), "end": end.normalize(), "gross": gross, "cost": gross - net, "position": x.side,
                     "angle": getattr(x, "angle", None), "entry_ts": t0, "exit_ts": end, "why": why, "strike": k, "right": right,
                     "expiry": exp.date(), "premium_in": px0, "premium_out": out, "qty": qty,
                     "spread_rs": (h_in + h_out) * qty, **{f"{kk}_rs": v for kk, v in parts.items()}})
        busy_until = end
    t = _finish(rows)
    t.attrs["skipped"] = skip
    return t


def _finish(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=None if rows else ["day", "end", "gross", "cost"])
    if df.empty:
        return pd.DataFrame(columns=["day", "end", "gross", "cost", "net"])
    df["net"] = df.gross - df.cost
    return df


CATALOG = {d.key: d for d in [
    Definition("daily_trend", "Daily trend",
               "Investors under-react to news and then chase it, and large funds rebalance over days, so moves "
               "that have begun tend to continue for a while. Trend-followers are paid for carrying the risk of reversals.",
               "futures", "bps of futures notional per session", {"lookback": 20}, daily_trend, 4.0),
    Definition("gap_fade", "Fade large opening gaps",
               "Overnight orders arrive at the open all at once and push the price past where it settles; liquidity "
               "providers who absorb them are paid by the partial reversal over the morning.",
               "futures", "bps of futures notional per trade", {"gap_sd": 1.0, "window": 60, "exit": "11:55"}, gap_fade, 8.0),
    Definition("premium_sell", "Sell defined-risk premium before expiry",
               "Option buyers pay for protection and for lottery-like payoffs, so implied volatility tends to sit above "
               "the volatility that follows. Sellers are paid for bearing crash risk; the wings cap the loss.",
               "options", "bps of the most the trade can lose", {"sessions_before": 2, "entry": "10:00", "short_em": 1.0, "wing_em": 1.0},
               premium_sell, 300.0),
    Definition("premium_sell_high_iv", "Sell defined-risk premium only when options are expensive",
               "The premium sellers earn should be largest when fear is high and options are dear. Suggested by the 2025-26 "
               "condors (all profit came from entries with at-the-money implied volatility of 18% or more), so it is judged only "
               "on data that sample never touched: 2022 to March 2025, and forward from registration.",
               "options", "bps of the most the trade can lose",
               {"sessions_before": 2, "entry": "10:00", "short_em": 1.0, "wing_em": 1.0, "iv_min": 0.18,
                "iv_definition": "Black-76, rate 6.5%, on mid prices at the first chain snapshot at or after 10:00, nearest expiry; "
                                 "strike where call and put mids are closest; forward = strike + call - put; time = calendar minutes "
                                 "to 15:30 on expiry / (365 x 24 x 60); average of the call and put implied volatilities"},
               premium_sell, 300.0,
               {"development": ["2022-01-01", "2024-09-30"], "holdout": ["2024-10-03", "2025-03-31"],
                "excluded": ["2025-04-01", "registration"], "forward_from": "registration"}),
    Definition("premium_sell_high_iv_close", "Sell defined-risk premium when options are expensive, at the close",
               "The same idea as premium_sell_high_iv, entered at the close two sessions before expiry so that it can be tested "
               "on NSE's end-of-day prices back to 2016: many separate high-volatility episodes the 2025-26 sample never saw.",
               "options", "bps of the most the trade can lose",
               {"sessions_before": 2, "entry": "15:25", "short_em": 1.0, "wing_em": 1.0, "iv_min": 0.18,
                "iv_definition": "Black-76, rate 6.5%, on closing prices (NSE bhavcopy, or the first snapshot at or after 15:25), nearest "
                                 "expiry; strike where call and put closes are closest; forward = strike + call - put; time = calendar "
                                 "minutes to 15:30 on expiry / (365 x 24 x 60); average of the call and put implied volatilities"},
               premium_sell, 300.0,
               {"development": ["2016-01-01", "2023-12-31"], "holdout": ["2024-01-03", "2025-03-31"],
                "excluded": ["2025-04-01", "registration"], "forward_from": "registration"}),
    Definition("angle_momentum", "Follow steep moves on the 3-minute chart",
               "A move that leaves a swing point at a steep angle, measured against the market's own recent range so the "
               "chart's scale does not matter, signals urgent buying or selling that tends to carry on for a while.",
               "futures1m", "bps of futures notional per trade",
               {"bar": "3min", "swing": 3, "atr": 14, "angle": 30.0, "min_bars": 5, "max_bars": 30, "first": "09:30",
                "last": "14:45", "flat": "15:15", "hold": 10, "stop_atr": 1.5}, angle_momentum, 8.0),
    Definition("angle_option", "Buy the at-the-money option on a steep 3-minute move, 20-point target",
               "The angle rule at 45 degrees, traded the way it is meant to be: buying the at-the-money option of the nearest "
               "expiry in the direction of the move, out at 20 premium points either way. Options cost far less than futures "
               "to trade for a 20-point aim; the question is whether the move carries far enough, soon enough.",
               "options1m", "rupees per lot per trade",
               {"bar": "3min", "swing": 3, "atr": 14, "angle": 45.0, "min_bars": 5, "max_bars": 30, "first": "09:30",
                "last": "14:45", "flat": "15:15", "strike": "ATM by put-call parity", "expiry": "nearest", "target": 20.0, "stop": 20.0},
               angle_option, 200.0),
    Definition("gap_option", "Buy an option against a large opening gap",
               "The gap-fade signal traded with options: a put after an unusually large gap up, a call after a large gap "
               "down, at the 09:18 candle. Fixed premium exits: -15 or +30 points.",
               "options1m", "rupees per lot per trade",
               {"signal": "gap", "gap_sd": 1.0, "window": 60, "flat": "15:15", "strike": "ATM by put-call parity",
                "expiry": "nearest", "target": 30.0, "stop": 15.0}, signal_option, 200.0),
    Definition("trend_option", "Buy an option in the direction of the 20-day trend",
               "The daily-trend signal traded with options: each morning at 09:18, a call if the index rose over the last "
               "20 sessions, a put if it fell. Fixed premium exits: -15 or +30 points, flat by 15:15.",
               "options1m", "rupees per lot per trade",
               {"signal": "trend", "lookback": 20, "flat": "15:15", "strike": "ATM by put-call parity", "expiry": "nearest",
                "target": 30.0, "stop": 15.0}, signal_option, 200.0),
    Definition("podcast_put_option", "Podcast put setup, buying the at-the-money put",
               "The podcast's put setup on 3-minute futures candles (lower band 20/2, below S1, Supertrend 10/4 down, "
               "RSI below 25, ADX below 30, after 09:20), buying the put. Fixed premium exits: -15 or +30 points.",
               "options1m", "rupees per lot per trade",
               {"signal": "podcast", "side": "put", "flat": "15:15", "strike": "ATM by put-call parity", "expiry": "nearest",
                "target": 30.0, "stop": 15.0}, signal_option, 200.0),
    Definition("podcast_call_option", "Podcast call setup, buying the at-the-money call",
               "The podcast's call setup on 3-minute futures candles (upper band 20/3.5, above R1, Supertrend 10/3 up, "
               "RSI above 75, Williams %R above -10), buying the call. Fixed premium exits: -15 or +30 points.",
               "options1m", "rupees per lot per trade",
               {"signal": "podcast", "side": "call", "flat": "15:15", "strike": "ATM by put-call parity", "expiry": "nearest",
                "target": 30.0, "stop": 15.0}, signal_option, 200.0),
    Definition("put_spread_weekly", "Weekly put credit spread, held all week",
               "Index puts are persistently expensive because funds buy them as crash insurance, and the market drifts up "
               "over time. Held for the whole week, the expected move is larger than in the two-day condor while two legs halve "
               "the brokerage, so costs are a smaller share; about fifty trades a year give the test real evidence.",
               "options", "bps of the most the trade can lose",
               {"cycle": "weekly", "entry": "15:25", "short_em": 1.0, "wing_em": 1.0}, put_spread, 300.0,
               {"development": ["2019-03-01", "2023-12-31"], "holdout": ["2024-01-03", "2025-03-31"],
                "excluded": ["2025-04-01", "registration"], "forward_from": "registration"}),
    Definition("put_spread_monthly", "Monthly put credit spread",
               "The same reasoning over a month: the expected move is several times the weekly one, so the same fixed charges "
               "are a small share of what the trade can earn or lose. Fewer trades, about twelve a year.",
               "options", "bps of the most the trade can lose",
               {"cycle": "monthly", "entry": "15:25", "short_em": 1.0, "wing_em": 1.0}, put_spread, 300.0,
               {"development": ["2016-01-01", "2023-12-31"], "holdout": ["2024-01-03", "2025-03-31"],
                "excluded": ["2025-04-01", "registration"], "forward_from": "registration"}),
    Definition("premium_sell_close", "Sell defined-risk premium every week, at the close",
               "The original premium-selling idea, every week regardless of volatility, entered at the close two sessions before "
               "expiry so that NSE's end-of-day prices can test it over 2016-2023. Registered after the high-volatility third of "
               "those weeks had been seen (premium_sell_high_iv_close), so it is not wholly blind; the other weeks were not looked at. "
               "April 2025 onward is excluded because that year's condors have been studied in detail.",
               "options", "bps of the most the trade can lose",
               {"sessions_before": 2, "entry": "15:25", "short_em": 1.0, "wing_em": 1.0},
               premium_sell, 300.0,
               {"development": ["2016-01-01", "2023-12-31"], "holdout": ["2024-01-03", "2025-03-31"],
                "excluded": ["2025-04-01", "registration"], "forward_from": "registration"}),
]}


# ---------------------------------------------------------------- registration
def signature(symbol: str, key: str, params: dict) -> str:
    raw = json.dumps({"symbol": symbol, "key": key, "params": params}, sort_keys=True)
    return "R:" + hashlib.sha1(raw.encode()).hexdigest()[:30]


def _periods(session, symbol: str, cfg: ResearchConfig) -> dict:
    fut = load_bars(session, symbol, "FUT")
    if fut.empty:
        raise ValueError(f"No futures bars stored for {symbol}.")
    sp = main_split(fut.index, cfg.discovery_frac, cfg.validation_frac, cfg.embargo_sessions, WARMUP_SESSIONS)
    d = lambda x: str(pd.Timestamp(x).date())
    return {"development": [d(sp.discovery[0]), d(sp.validation[-1])], "holdout": [d(sp.holdout[0]), d(sp.holdout[-1])],
            "forward_from": d(sessions_of(fut.index)[-1] + np.timedelta64(1, "D"))}


def _fixed(p: dict) -> dict:
    """Fixed dates; 'registration' means today (exclusion) or tomorrow (forward)."""
    today = now_ist().date()
    out = {k: list(v) if isinstance(v, list) else v for k, v in p.items()}
    if out.get("excluded") and out["excluded"][1] == "registration":
        out["excluded"][1] = str(today)
    if out.get("forward_from") == "registration":
        out["forward_from"] = str(today + pd.Timedelta(days=1))
    return out


def register(session, symbol: str, key: str, params: dict | None = None, cfg: ResearchConfig | None = None,
             note: str = "") -> Registration:
    if key not in CATALOG:
        raise ValueError(f"Unknown hypothesis {key!r}. Known: {', '.join(CATALOG)}")
    cfg = cfg or ResearchConfig(symbol=symbol)
    params = {**CATALOG[key].params, **(params or {})}
    sig = signature(symbol, key, params)
    old = session.scalar(select(Registration).where(Registration.signature == sig))
    if old is not None:
        return old
    reason = CATALOG[key].reason
    changed = {k: v for k, v in params.items() if CATALOG[key].params.get(k) != v}
    if changed:
        reason += f" Registered with changed settings {json.dumps(changed)}" + (f": {note}" if note else ".")
    r = Registration(key=key, symbol=symbol, signature=sig, params=params, reason=reason,
                     registered_at=now_ist(), periods=_fixed(CATALOG[key].periods) if CATALOG[key].periods else _periods(session, symbol, cfg),
                     result={})
    session.add(r)
    session.commit()
    return r


# ---------------------------------------------------------------- evaluation
def _summary(t: pd.DataFrame, sessions: np.ndarray, cfg: ResearchConfig, edge: float) -> dict:
    n = len(t)
    out = {"trades": int(n)}
    if n == 0:
        return out
    net, day = t.net.to_numpy(float), pd.DatetimeIndex(t.day).to_numpy()
    # Episodes, where defined, are the unit of independence: trades in one volatility episode count once.
    m, tt, k = daily_t(net, t.episode.to_numpy() if "episode" in t else day)
    out.update(gross=float(t.gross.mean()), cost=float(t.cost.mean()), net=m, t=tt, days=k,
               p=float(norm.sf(tt)) if n >= 3 else 1.0, win=float((net > 0).mean()),
               worst=float(net.min()), worst_month=None)
    months = t.assign(m=pd.DatetimeIndex(t.day).strftime("%Y-%m")).groupby("m").net.sum()
    out["worst_month"] = {"month": months.idxmin(), "net": float(months.min())} if len(months) else None
    cum = np.cumsum(net)
    out["drawdown"] = float((cum - np.maximum.accumulate(np.r_[0.0, cum])[1:]).min()) if n else None
    out["worst_3"] = float(pd.Series(net).rolling(3).sum().min()) if n >= 3 else None
    wins = net[net > 0]
    out["tail_ratio"] = float(-net.min() / wins.mean()) if len(wins) and net.min() < 0 else None
    if "episode" in t:
        ep = t.assign(net_=net).groupby("episode").agg(start=("day", "min"), end=("day", "max"), trades=("net_", "size"), net=("net_", "sum"))
        out["episodes"] = [{"start": str(pd.Timestamp(r.start).date()), "end": str(pd.Timestamp(r.end).date()), "trades": int(r.trades),
                            "net": float(r.net)} for r in ep.itertuples()]
        tot = ep.net.sum()
        out["best_episode_share"] = float(ep.net.max() / tot) if tot > 0 else None
    pos = months[months > 0]
    out["best_month_share"] = float(pos.max() / months.sum()) if months.sum() > 0 else None
    # Stability: five blocks of sessions; Cochran's Q on block means.
    blocks = []
    for b in np.array_split(sessions, BLOCKS):
        x = t[pd.DatetimeIndex(t.day).isin(pd.DatetimeIndex(b))]
        if len(x) >= 3:
            bm, bt, _ = daily_t(x.net.to_numpy(float), pd.DatetimeIndex(x.day).to_numpy())
            se = abs(bm / bt) if bt else float(x.net.std(ddof=1) / math.sqrt(len(x)))
            blocks.append((bm, se, len(x)))
        else:
            blocks.append((float(x.net.mean()) if len(x) else None, None, len(x)))
    out["blocks"] = [{"net": b[0], "trades": b[2]} for b in blocks]
    out["blocks_positive"] = sum(1 for b in blocks if b[0] is not None and b[0] > 0)
    use = [(b[0], b[1]) for b in blocks if b[1]]
    if len(use) >= 3:
        w = np.array([1 / s ** 2 for _, s in use])
        mm = np.array([x for x, _ in use])
        pooled = (w * mm).sum() / w.sum()
        out["stability_p"] = float(chi2.sf((w * (mm - pooled) ** 2).sum(), len(use) - 1))
    # Power: the smallest net edge these trades could show, and the trades needed to show `edge`.
    if n >= 5 and tt:
        se = abs(m / tt)
        z = norm.isf(cfg.validation_fdr) + norm.isf(.20)
        out["detectable"] = float(z * se)
        out["needed_for_edge"] = int(math.ceil((z * se * math.sqrt(n) / edge) ** 2)) if edge > 0 else None
    return out


COST_ITEMS = ["brokerage", "gst_on_brokerage", "stt", "exercise_stt", "exchange", "gst_on_fees", "stamp", "sebi", "spread"]


def _cost_items(t: pd.DataFrame) -> dict:
    """Average rupees per condor (per lot), item by item, and the total in bps of the most it can lose."""
    out = {k: float(t[f"{k}_rs"].mean()) for k in COST_ITEMS if f"{k}_rs" in t}
    total = t[[f"{k}_rs" for k in COST_ITEMS if f"{k}_rs" in t]].sum(axis=1)
    out["total"] = float(total.mean())
    out["lot"] = sorted({int(x) for x in t.qty})
    if "risk" in t:                                    # spreads: also as a share of the most the trade can lose
        out["total_bps"] = float((total / (t.risk * t.qty) * 1e4).mean())
        out["max_loss"] = float((t.risk * t.qty).mean())
    return out


def _unit(t: pd.DataFrame):
    """Rupees per lot to the report's unit: bps of the maximum loss for spreads, rupees for bought options."""
    return 1e4 / (t.risk * t.qty) if "risk" in t else 1.0


def _lots(t: pd.DataFrame, sessions, cfg, target) -> list:
    """Brokerage is ₹20 per order whatever its size; with L lots per order each lot carries 1/L of it.
    One lot per order is the headline; this shows what larger orders would change."""
    fixed = t.brokerage_rs + t.gst_on_brokerage_rs
    out = []
    for L in (1, 5, 10):
        adj = t.assign(net=t.net + fixed * (1 - 1 / L) * _unit(t))
        x = _summary(adj, sessions, cfg, target)
        out.append({"lots": L, "net": x.get("net"), "t": x.get("t"), "cost": float((adj.gross - adj.net).mean())})
    return out


def _gates(s: dict, q: float | None, cfg: ResearchConfig) -> dict:
    g = {"trades": (s["trades"] >= cfg.min_trades, f"{s['trades']} trades; at least {cfg.min_trades} needed.")}
    if s["trades"] == 0:
        return g
    g["significant"] = (q is not None and q <= cfg.validation_fdr and s["net"] > 0,
                        f"Net {s['net']:+.1f} after costs, t {s['t']:+.2f}; false-discovery rate {q:.3f} across every registration for this symbol.")
    g["stable"] = (s["blocks_positive"] >= 3 and (s.get("stability_p") is None or s["stability_p"] >= .10),
                   f"{s['blocks_positive']} of {BLOCKS} periods positive" + (f"; stability p {s['stability_p']:.2f}." if s.get("stability_p") is not None else "."))
    if "episodes" in s:
        e, sh = s["episodes"], s.get("best_episode_share")
        g["episodes"] = (len(e) >= 4 and sh is not None and sh <= .5,
                         f"{len(e)} separate volatility episodes (at least 4 needed); "
                         + ("no overall profit." if sh is None else f"the best supplies {sh:.0%} of the profit (at most 50%)."))
    share = s.get("best_month_share")
    g["months"] = (share is not None and share <= cfg.max_month_share,
                   "No overall profit." if share is None else f"The best month made {share:.0%} of the total net profit"
                   + (" (other months lost money)." if share > 1 else f"; at most {cfg.max_month_share:.0%} is allowed."))
    return g


def _slice(t: pd.DataFrame, a, b) -> pd.DataFrame:
    """Trades entered AND finished inside [a, b]; a trade that crosses a period boundary belongs to neither."""
    if t.empty:
        return t
    d, e = pd.DatetimeIndex(t.day).normalize(), pd.DatetimeIndex(t.end).normalize()
    return t[(d >= pd.Timestamp(a)) & (e <= pd.Timestamp(b))]


def load_data(session, symbol: str, cfg: ResearchConfig, need_options: bool, need_minute: bool = False,
              need_option_bars: bool = False) -> Data:
    fut, spot = load_bars(session, symbol, "FUT"), load_bars(session, symbol, "SPOT")
    snaps = load_snapshots(session, symbol) if need_options else pd.DataFrame()
    minute, kind = None, ""
    if need_minute:
        # Futures 1-minute bars where they exist; otherwise the index's, standing in for the futures price path.
        minute, kind = load_bars(session, symbol, "FUT1"), "FUT1"
        if minute.empty:
            minute, kind = load_bars(session, symbol, "SPT1"), "SPT1"
    obars = load_option_bars(session, symbol) if need_option_bars else None
    return Data(symbol, fut, spot, snaps, 0.0, cfg.slippage_bps, minute, kind, obars)


def data_days(D: Data, kind: str) -> np.ndarray:
    """The sessions that have the data a hypothesis trades on, for splitting its periods."""
    if kind == "options1m":
        return np.unique(D.option_bars.ts.dt.normalize().to_numpy()) if D.option_bars is not None and len(D.option_bars) else np.array([], dtype="datetime64[ns]")
    if kind == "futures1m":
        return sessions_of(D.minute.index) if D.minute is not None and len(D.minute) else np.array([], dtype="datetime64[ns]")
    if kind == "options":
        return np.unique(D.snaps.ts.dt.normalize().to_numpy()) if len(D.snaps) else np.array([], dtype="datetime64[ns]")
    return sessions_of(D.fut.index)


def trading_days(D: Data) -> np.ndarray:
    """Every session with futures bars or option prices. History before the futures bars (2016-2024 from
    end-of-day option files) must still be split into periods for the stability check."""
    days = [sessions_of(D.fut.index)]
    if len(D.snaps):
        days.append(np.unique(D.snaps.ts.dt.normalize().to_numpy()))
    return np.unique(np.concatenate(days))


def run(session, symbol: str, cfg: ResearchConfig | None = None) -> dict:
    """Evaluate every registration for `symbol`. The holdout is opened at most once per registration."""
    cfg = cfg or ResearchConfig(symbol=symbol)
    regs = list(session.scalars(select(Registration).where(Registration.symbol == symbol).order_by(Registration.id)))
    if not regs:
        raise ValueError(f"Nothing is registered for {symbol}. Register a hypothesis first.")
    D = load_data(session, symbol, cfg, any(CATALOG[r.key].data == "options" for r in regs),
                  any(CATALOG[r.key].data in ("futures1m", "options1m") for r in regs),
                  any(CATALOG[r.key].data == "options1m" for r in regs))
    allsess = trading_days(D)
    trades, dev = {}, {}
    for r in regs:
        trades[r.id] = CATALOG[r.key].fn(D, r.params)
        a, b = r.periods["development"]
        own = data_days(D, CATALOG[r.key].data)
        own = own if len(own) else allsess
        sess = own[(own >= np.datetime64(a)) & (own <= np.datetime64(b))]
        dt = _slice(trades[r.id], a, b)
        dev[r.id] = _summary(dt, sess, cfg, CATALOG[r.key].target)
        if "brokerage_rs" in dt and len(dt):
            dev[r.id]["costs_rs"] = _cost_items(dt)
            dev[r.id]["lots"] = _lots(dt, sess, cfg, CATALOG[r.key].target)
    # One correction across EVERY registration for the symbol, including those with too little data.
    p = np.array([dev[r.id].get("p", 1.0) if dev[r.id]["trades"] >= cfg.min_trades else 1.0 for r in regs])
    q = dict(zip([r.id for r in regs], benjamini_hochberg(p)))
    out = []
    for r in regs:
        s = dev[r.id]
        g = _gates(s, q[r.id], cfg)
        passed = all(x[0] for x in g.values())
        ho = r.holdout
        if passed and ho is None:
            ho = _open_holdout(session, r, trades[r.id], cfg, allsess, CATALOG[r.key].target)
            r.holdout = ho
        f0 = r.periods["forward_from"]
        fsess = allsess[allsess >= np.datetime64(f0)]
        fwd = _summary(_slice(trades[r.id], f0, "2100-01-01"), fsess, cfg, CATALOG[r.key].target)
        if s["trades"] < cfg.min_trades:
            status = "Too little data on development"
        elif not passed:
            status = "Rejected on development data"
        elif ho and ho["passed"]:
            status = "Passed the holdout: track it forward in paper trading"
        elif ho:
            status = "Failed on the holdout"
        else:
            status = "Rejected on development data"
        tt = trades[r.id]
        res = {"skipped": dict(tt.attrs.get("skipped", {})), "status": status,
               "prices": ({"FUT1": "1-minute futures bars", "SPT1": "1-minute index bars standing in for futures (futures costs charged)"}
                          .get(D.minute_kind, "none: import or fetch 1-minute bars") if CATALOG[r.key].data == "futures1m" else None),
               "assumed_spread_trades": int(tt["assumed_spread"].sum()) if "assumed_spread" in tt else 0, "development": s, "q": float(q[r.id]), "gates": {k: {"passed": bool(v[0]), "detail": v[1]} for k, v in g.items()},
               "forward": fwd, "evaluated": now_ist().isoformat(), "edge_for_power": CATALOG[r.key].target}
        r.result = res
        out.append(_view(r))
    session.commit()
    return {"symbol": symbol, "registrations": out, "options_quotes": int(len(D.snaps)),
            "option_sessions": int(D.snaps.ts.dt.normalize().nunique()) if len(D.snaps) else 0}


def _open_holdout(session, r: Registration, t: pd.DataFrame, cfg, allsess, edge) -> dict:
    a, b = r.periods["holdout"]
    A, B = pd.Timestamp(a).to_pydatetime(), (pd.Timestamp(b) + pd.Timedelta(hours=23, minutes=59)).to_pydatetime()
    L = HoldoutLook
    if session.scalar(select(L.id).where(L.symbol == r.symbol, L.signature == r.signature)) is None:
        session.add(L(symbol=r.symbol, signature=r.signature, start=A, end=B, job_id=-r.id))
        session.flush()
    looks = session.scalar(select(func.count(func.distinct(L.signature))).where(L.symbol == r.symbol, L.start <= B, L.end >= A))
    sess = allsess[(allsess >= np.datetime64(a)) & (allsess <= np.datetime64(b))]
    s = _summary(_slice(t, a, b), sess, cfg, edge)
    limit = cfg.holdout_alpha / max(looks, 1)
    ok = s["trades"] >= 10 and s.get("net", 0) > 0 and s.get("p", 1) <= limit
    return {**s, "looks": int(looks), "limit": limit, "passed": bool(ok), "opened": now_ist().isoformat(),
            "detail": f"{looks} hypotheses have now been shown this holdout, so the limit is p ≤ {limit:.4f}."}


def _view(r: Registration) -> dict:
    d = CATALOG[r.key]
    return {"id": r.id, "key": r.key, "title": d.title, "reason": r.reason, "data": d.data, "unit": d.unit, "params": r.params,
            "signature": r.signature, "registered_at": r.registered_at.isoformat(), "periods": r.periods,
            "result": r.result or {}, "holdout": r.holdout}


def listing(session, symbol: str | None = None) -> dict:
    q = select(Registration).order_by(Registration.id)
    if symbol:
        q = q.where(Registration.symbol == symbol)
    regs = [{**_view(r), "symbol": r.symbol} for r in session.scalars(q)]
    return {"catalog": [{"key": d.key, "title": d.title, "reason": d.reason, "data": d.data, "params": d.params, "unit": d.unit, "target": d.target} for d in CATALOG.values()],
            "registrations": regs}


def format_report(d: dict) -> str:
    fx = lambda x, n=1: "n/a" if x is None else f"{x:+.{n}f}"
    L = [f"Registered hypotheses, {d['symbol']}. Option chain data: {d['options_quotes']:,} quotes over {d['option_sessions']} sessions.", ""]
    for r in d["registrations"]:
        res, s = r["result"], r["result"].get("development", {})
        per = r["periods"]
        L += [f"{r['title']} ({r['key']}), registered {r['registered_at'][:10]}. {res.get('status', '')}"
              + (f"\n  Never judged on {per['excluded'][0]} to {per['excluded'][1]}: the sample this idea came from." if per.get("excluded") else ""),
              f"  Why it might work: {r['reason']}",
              f"  Settings, fixed: {json.dumps(r['params'])}. Results in {r['unit']}."]
        L.append(f"  Development {per['development'][0]} to {per['development'][1]}: {s.get('trades', 0)} trades"
                 + (f", gross {fx(s['gross'])}, costs {s['cost']:.1f}, net {fx(s['net'])} (t {fx(s['t'], 2)}), win rate {s['win']:.0%}, "
                    f"false-discovery rate {res['q']:.3f}" if s.get("trades") else ""))
        for k, g in res.get("gates", {}).items():
            L.append(f"    {'PASS' if g['passed'] else 'FAIL'}  {g['detail']}")
        c = s.get("costs_rs")
        if c:
            L.append(f"  Costs per trade, rupees per lot (lot {'/'.join(map(str, c['lot']))}"
                     + (f"; average maximum loss ₹{c['max_loss']:,.0f}" if "max_loss" in c else "") + "): "
                     + ", ".join(f"{k.replace('_', ' ')} ₹{c[k]:,.1f}" for k in COST_ITEMS if k in c)
                     + f". Total ₹{c['total']:,.0f}" + (f", {c['total_bps']:.0f} bps of the maximum loss." if "total_bps" in c else "."))
            L.append("  Lots per order (brokerage is ₹20 an order whatever its size; the headline is 1): "
                     + "; ".join(f"{x['lots']} lot{'s' if x['lots'] > 1 else ''}: costs {x['cost']:.0f}, net {fx(x['net'])} (t {fx(x['t'], 2)})"
                                 for x in s.get("lots", [])) + ".")
        if res.get("prices"):
            L.append(f"  Prices: {res['prices']}.")
        if res.get("assumed_spread_trades"):
            L.append(f"  {res['assumed_spread_trades']} trades were priced from last trades with an assumed half-spread of "
                     f"₹{ASSUMED_HALF[0]:.2f} or {ASSUMED_HALF[1]:.1%} of the price, because the data has no bid or ask.")
        if res.get("skipped"):
            L.append("  Entries skipped: " + "; ".join(f"{k} ({n})" for k, n in res["skipped"].items()) + ".")
        if s.get("detectable") is not None:
            L.append(f"  Power: these trades could show a net edge of {s['detectable']:.1f} or more; "
                     f"showing {res['edge_for_power']:g}, the smallest edge worth having (set in advance), would take about {s['needed_for_edge']:,} trades.")
        if s.get("trades"):
            wm = s.get("worst_month") or {}
            L.append(f"  Risk: worst trade {fx(s['worst'])}; worst month {wm.get('month')} {fx(wm.get('net'))} in total; "
                     f"largest drawdown {fx(s.get('drawdown'))}; worst 3 trades in a row {fx(s.get('worst_3'))}"
                     + (f"; worst loss = {s['tail_ratio']:.1f} average wins." if s.get("tail_ratio") else "."))
            for e in s.get("episodes", [])[:20]:
                L.append(f"    Episode {e['start']} to {e['end']}: {e['trades']} trades, net {fx(e['net'])}")
        ho = r["holdout"]
        if ho:
            L.append(f"  Holdout {per['holdout'][0]} to {per['holdout'][1]}, opened {ho['opened'][:10]}: {ho['trades']} trades, net {fx(ho.get('net'))}, "
                     f"p {ho.get('p', 1):.4f}. {ho['detail']} {'PASSED' if ho['passed'] else 'FAILED'}.")
        else:
            L.append("  Holdout: not opened. It is opened once, only for an idea that passes on development.")
        f = res.get("forward", {})
        L.append(f"  Forward, from {per['forward_from']}: {f.get('trades', 0)} trades" + (f", net {fx(f['net'])} (t {fx(f['t'], 2)})" if f.get("trades") else
                 ". This is data no research could have seen; it grows as the collector runs."))
        L.append("")
    L.append("Every registration counts in the false-discovery correction for good, including ones with too little data.")
    return "\n".join(L)


# ---------------------------------------------------------------- premium-selling diagnostics
def condor_diagnostics(session, symbol: str, cfg: ResearchConfig | None = None, key: str = "premium_sell") -> dict:
    """Where the condors' result came from, on development (and forward) data only. Descriptive: it
    changes no setting and opens no holdout. Per trade: implied against realised move, premium against
    payout, entry Greeks, the change in implied volatility, and results by market regime and by cost."""
    cfg = cfg or ResearchConfig(symbol=symbol)
    r = session.scalar(select(Registration).where(Registration.symbol == symbol, Registration.key == key).order_by(Registration.id))
    if r is None:
        raise ValueError(f"{key} is not registered for {symbol}.")
    D = load_data(session, symbol, cfg, True)
    a, b = r.periods["development"]
    keep = lambda t: pd.concat([_slice(t, a, b).assign(period="development"),
                                _slice(t, r.periods["forward_from"], "2100-01-01").assign(period="forward")])
    t = keep(premium_sell(D, r.params))
    if t.empty:
        return {"symbol": symbol, "trades": 0}
    t = t.assign(premium=t.credit_mid * t.qty, max_loss=t.risk * t.qty, payout_rs=t.payout * t.qty,
                 net_rs=t.net / 1e4 * t.risk * t.qty, gross_rs=t.gross / 1e4 * t.risk * t.qty,
                 move=t.settle - t.fwd)
    t["ratio"] = t.move.abs() / t.em
    t["iv_change"] = t.iv_next / t.iv_entry - 1
    per = []
    for x in t.itertuples():
        per.append({"entry": str(x.entry_ts), "expiry": str(pd.Timestamp(x.end).date()), "forward": x.fwd, "implied_move": x.em, "move": x.move,
                    "ratio": x.ratio, "strikes": [x.long_put, x.short_put, x.short_call, x.long_call], "premium": x.premium, "max_loss": x.max_loss,
                    "payout": x.payout_rs, "theta_day": x.theta_day, "vega_pt": x.vega_pt, "move_1pct": x.move_1pct,
                    "iv_entry": x.iv_entry, "iv_next": x.iv_next, "gross": x.gross_rs, "net": x.net_rs, "net_bps": x.net, "period": x.period})
    # A. implied against realised
    bands = pd.cut(t.ratio, [0, .5, 1, 1.5, np.inf], labels=["under 0.5", "0.5 to 1", "1 to 1.5", "over 1.5"], right=False)
    ratio = {str(k): {"trades": int(len(g)), "net": float(g.net_rs.sum())} for k, g in t.groupby(bands, observed=False)}
    # B. theta against what happened
    theta = {"premium": float(t.premium.sum()), "payout": float(t.payout_rs.sum()), "gross": float(t.gross_rs.sum()),
             "net": float(t.net_rs.sum()), "costs": float((t.gross_rs - t.net_rs).sum()),
             "theta_day": float(t.theta_day.mean()) if t.theta_day.notna().any() else None,
             "move_1pct": float(t.move_1pct.mean()) if t.move_1pct.notna().any() else None,
             "vega_pt": float(t.vega_pt.mean()) if t.vega_pt.notna().any() else None}
    # C. tail compensation
    los = t[t.net_rs <= 0]
    tail = {"losing": int(len(los)), "premium_all": float(t.premium.sum()), "payout_losing": float(los.payout_rs.sum()),
            "worst": float(t.net_rs.min()), "avg_premium": float(t.premium.mean()),
            "worst_in_weeks": float(-t.net_rs.min() / t.net_rs[t.net_rs > 0].mean()) if (t.net_rs > 0).any() else None}
    # Regimes
    def group(lab):
        return [{"regime": str(k), "trades": int(len(g)), "net": float(g.net_rs.sum()), "avg": float(g.net_rs.mean()),
                 "win": float((g.net_rs > 0).mean())} for k, g in t.groupby(lab, observed=True)]
    during = np.select([t.ratio < .5, t.ratio < 1, t.move > 0], ["Range: stayed within half the implied move", "Moderate: within the implied move",
                                                                  "Strong rise: beyond the implied move"], "Strong fall: beyond the implied move")
    ivr = np.select([t.iv_change.isna(), (t.ratio >= 1) & (t.iv_change > .10), t.iv_change > .10, t.iv_change < -.10],
                    ["Not measured", "Volatility spike: big move and implied volatility up over 10%", "Implied volatility up over 10%",
                     "Implied volatility down over 10%"], "Implied volatility roughly steady")
    tb = t.trend_before.astype(float)
    before = np.select([tb.isna(), tb > .02, tb < -.02], ["Not measured", "Rising over 2% in the 5 sessions before", "Falling over 2% in the 5 sessions before"],
                       "Flat before entry")
    regimes = {"during": group(during), "volatility": group(ivr), "before": group(before)}
    # Costs
    sens = []
    for m in (1.0, 2.0, 3.0):
        x = keep(premium_sell(D, r.params, spread_mult=m)) if m != 1.0 else t
        dev = x[x.period == "development"]
        mm, tt, _ = daily_t(dev.net.to_numpy(float), pd.DatetimeIndex(dev.day).to_numpy()) if len(dev) else (None, None, 0)
        sens.append({"spread": m, "trades": int(len(dev)), "net_bps": mm, "t": tt,
                     "net_rs": float((dev.net / 1e4 * dev.risk * dev.qty).sum()) if len(dev) else None})
    return {"symbol": symbol, "registration": r.id, "trades": int(len(t)), "periods": r.periods, "per_trade": per, "ratio": ratio,
            "ratio_mean": float(t.ratio.mean()), "ratio_median": float(t.ratio.median()), "within": float((t.ratio < 1).mean()),
            "implied_mean": float(t.em.mean()), "realised_mean": float(t.move.abs().mean()), "theta": theta, "tail": tail,
            "regimes": regimes, "costs": sens, "assumed_spread": bool(t.assumed_spread.any())}


def format_diagnostics(d: dict) -> str:
    if not d.get("trades"):
        return f"No premium-selling trades for {d['symbol']} on development or forward data."
    rs = lambda x: "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"₹{x:,.0f}"
    th, tl = d["theta"], d["tail"]
    L = [f"Premium-selling diagnostics, {d['symbol']}: {d['trades']} condors on development and forward data, rupees per lot. "
         "Settings unchanged; the holdout is not used.", ""]
    L += ["A. Implied move against realised move (move from entry to settlement, divided by the at-the-money straddle at entry)",
          f"  Average implied move {d['implied_mean']:,.0f} points; average realised move {d['realised_mean']:,.0f} points. "
          f"Ratio: mean {d['ratio_mean']:.2f}, median {d['ratio_median']:.2f}; within the implied move {d['within']:.0%} of the time.",
          f"  {'Ratio':<11}{'Trades':>7}{'Net':>12}"]
    for k, v in d["ratio"].items():
        L.append(f"  {k:<11}{v['trades']:>7}{rs(v['net']):>12}")
    L += ["  The short strikes sit one straddle out, about 0.8 standard deviations, so a ratio near 1 or above reaches them.", "",
          "B. Is theta paying?",
          f"  Premium collected at mid {rs(th['premium'])}. Paid out at expiry {rs(th['payout'])}. Before costs {rs(th['gross'])}; "
          f"costs and spread {rs(th['costs'])}; net {rs(th['net'])}.",
          f"  If the index had finished where it started, every condor would have kept its whole premium: that is the theta side. "
          f"The payout is what movement took back.",
          f"  At entry, on average: theta {rs(th['theta_day'])} a day; a 1% move either way costs {rs(-th['move_1pct'] if th['move_1pct'] is not None else None)}; "
          f"one volatility point costs {rs(-th['vega_pt'] if th['vega_pt'] is not None else None)}.", "",
          "C. Tail compensation",
          f"  {tl['losing']} losing trades paid out {rs(tl['payout_losing'])}, against {rs(tl['premium_all'])} premium collected on all trades.",
          f"  Average premium {rs(tl['avg_premium'])}; worst trade {rs(tl['worst'])}, equal to about "
          f"{tl['worst_in_weeks']:.0f} average winning trades." if tl["worst_in_weeks"] else "", ""]
    L.append("D. Results by market regime")
    for name, rows in (("During the trade", d["regimes"]["during"]), ("Implied volatility, entry to the next session", d["regimes"]["volatility"]),
                       ("Before entry", d["regimes"]["before"])):
        L.append(f"  {name}:")
        for x in rows:
            L.append(f"    {x['regime']:<62}{x['trades']:>4} trades {rs(x['net']):>10} total, {rs(x['avg']):>8} each, win {x['win']:.0%}")
    L += ["", "E. Costs (development)" + (" — spreads are assumed: the data has no bid or ask" if d["assumed_spread"] else ""),
          f"  {'Spread':<10}{'Trades':>7}{'Net bps of max loss':>21}{'t':>7}{'Net':>12}"]
    for c in d["costs"]:
        L.append(f"  {c['spread']:.0f}x{'':<8}{c['trades']:>7}{'n/a' if c['net_bps'] is None else format(c['net_bps'], '+.0f'):>21}"
                 f"{'n/a' if c['t'] is None else format(c['t'], '+.2f'):>7}{rs(c['net_rs']):>12}")
    L += ["", "Per trade:", f"  {'Entry':<17}{'Implied':>8}{'Moved':>8}{'Ratio':>6}{'Premium':>9}{'Max loss':>10}{'Payout':>9}{'Theta/day':>10}"
          f"{'IV in':>7}{'IV next':>8}{'Net':>9}"]
    for x in d["per_trade"]:
        iv = lambda v: "  n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.0%}"
        L.append(f"  {x['entry'][:16]:<17}{x['implied_move']:>8,.0f}{x['move']:>+8,.0f}{x['ratio']:>6.2f}{x['premium']:>9,.0f}{x['max_loss']:>10,.0f}"
                 f"{x['payout']:>9,.0f}{(x['theta_day'] or 0):>10,.0f}{iv(x['iv_entry']):>7}{iv(x['iv_next']):>8}{x['net']:>+9,.0f}"
                 + ("  forward" if x["period"] == "forward" else ""))
    L.append("\nThese describe the registered test's trades. A setting suggested by them is a new registration, judged only on unseen data.")
    return "\n".join(l for l in L if l is not None)



# ---------------------------------------------------------------- put spreads against their market exposure
def _put_delta(fwd, k, mid, t):
    """Black-76 delta of a put from its own implied volatility (a numerical derivative)."""
    iv = implied_vol(np.array([mid]), fwd, np.array([k]), t, np.array([False]))[0]
    if np.isnan(iv) or t <= 0:
        return None
    h = fwd * 1e-4
    up, dn = black76(fwd + h, k, t, iv, False), black76(fwd - h, k, t, iv, False)
    return float((up - dn) / (2 * h))


def spread_benchmark(session, symbol: str, key: str = "put_spread_weekly", cfg: ResearchConfig | None = None) -> dict:
    """How much of a put spread's result is simply market exposure. At entry the spread behaves like a small
    long futures position (its delta). That position, held unchanged to expiry, is the benchmark; what is
    left is the part earned from the puts' price. Development and forward data only; descriptive. The
    benchmark is a measuring stick, not a tradable hedge: it has no costs and needs fractional lots."""
    from scipy.stats import t as tdist
    cfg = cfg or ResearchConfig(symbol=symbol)
    r = session.scalar(select(Registration).where(Registration.symbol == symbol, Registration.key == key).order_by(Registration.id))
    if r is None:
        raise ValueError(f"{key} is not registered for {symbol}.")
    if CATALOG[key].fn is not put_spread:
        raise ValueError("The market-exposure comparison is for the put spreads.")
    D = load_data(session, symbol, cfg, True)
    t = put_spread(D, r.params)
    a, b = r.periods["development"]
    t = pd.concat([_slice(t, a, b).assign(period="development"), _slice(t, r.periods["forward_from"], "2100-01-01").assign(period="forward")])
    if t.empty:
        return {"symbol": symbol, "key": key, "trades": 0}
    yrs = [_tyears(e, x) for e, x in zip(t.entry_ts, t.end)]
    delta = [(-(_put_delta(f, sp, ms, y) or np.nan) + (_put_delta(f, lp, ml, y) or np.nan))
             for f, sp, lp, ms, ml, y in zip(t.fwd, t.short_put, t.long_put, t.sp_mid, t.lp_mid, yrs)]
    t = t.assign(delta=delta, move=t.settle - t.fwd)
    t["market"] = t.delta * t.move / t.risk * 1e4          # bps of the most the trade can lose
    t["excess"] = t.gross - t.market
    t["ret"] = t.move / t.fwd * 100
    dev = t[(t.period == "development") & t.delta.notna()]
    out = {"symbol": symbol, "key": key, "trades": int(len(dev)), "forward_trades": int((t.period == "forward").sum()),
           "unmeasured": int(t.delta.isna().sum())}
    if len(dev) < 5:
        return out
    day = pd.DatetimeIndex(dev.day).to_numpy()
    for col in ("gross", "market", "excess", "net"):
        m, tt, _ = daily_t(dev[col].to_numpy(float), day)
        out[col] = {"mean": m, "t": tt}
    out["excess_net"] = dict(zip(("mean", "t"), daily_t((dev.net - dev.market).to_numpy(float), day)[:2]))
    out["delta"] = float(dev.delta.mean())
    out["delta_1pct"] = float((dev.delta * dev.fwd * .01 / dev.risk * 1e4).mean())   # bps of max loss for a 1% rise
    # Regression of the before-cost result on the market's move over the trade.
    X = np.c_[np.ones(len(dev)), dev.ret.to_numpy()]
    y = dev.gross.to_numpy()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    cov = (e @ e) / (len(y) - 2) * np.linalg.inv(X.T @ X)
    out["regression"] = {"alpha": float(beta[0]), "alpha_t": float(beta[0] / np.sqrt(cov[0, 0])), "per_pct": float(beta[1]),
                         "per_pct_t": float(beta[1] / np.sqrt(cov[1, 1])), "r2": float(1 - (e @ e) / ((y - y.mean()) @ (y - y.mean())))}
    out["index_return"] = float((dev.ret / 100 + 1).prod() - 1)
    bands = [("Fell over 2%", dev.ret < -2), ("Fell 0-2%", (dev.ret >= -2) & (dev.ret < 0)), ("Rose 0-2%", (dev.ret >= 0) & (dev.ret < 2)),
             ("Rose over 2%", dev.ret >= 2)]
    out["by_move"] = [{"move": k, "trades": int(m.sum()), "gross": float(dev.gross[m].mean()) if m.any() else None,
                       "market": float(dev.market[m].mean()) if m.any() else None, "excess": float(dev.excess[m].mean()) if m.any() else None}
                      for k, m in bands]
    yr = dev.assign(y=pd.DatetimeIndex(dev.day).year).groupby("y")
    out["by_year"] = [{"year": int(k), "trades": int(len(g)), "gross": float(g.gross.mean()), "market": float(g.market.mean()),
                       "excess": float(g.excess.mean()), "index": float((g.ret / 100 + 1).prod() - 1)} for k, g in yr]
    return out


def format_benchmark(d: dict) -> str:
    if not d.get("gross"):
        return f"Not enough {d.get('key')} trades to compare ({d.get('trades', 0)})."
    f = lambda x, n=1: "n/a" if x is None else f"{x:+.{n}f}"
    rg = d["regression"]
    L = [f"{d['key']} against its market exposure, {d['symbol']}: {d['trades']} development trades, bps of the most each trade can lose. "
         "The holdout is not used.", "",
         f"  At entry the spread behaves like a long futures position of {d['delta']:.2f} index units per unit: a 1% rise is worth about "
         f"{d['delta_1pct']:+.0f} bps of the maximum loss. Over these trades the index moved {d['index_return']:+.0%} in total.",
         "",
         f"  {'':<38}{'Average':>9}{'t':>7}",
         f"  {'Before costs':<38}{f(d['gross']['mean']):>9}{f(d['gross']['t'], 2):>7}",
         f"  {'Market exposure (the benchmark)':<38}{f(d['market']['mean']):>9}{f(d['market']['t'], 2):>7}",
         f"  {'Beyond the market, before costs':<38}{f(d['excess']['mean']):>9}{f(d['excess']['t'], 2):>7}",
         f"  {'Beyond the market, after costs':<38}{f(d['excess_net']['mean']):>9}{f(d['excess_net']['t'], 2):>7}",
         "",
         f"  Regression of the before-cost result on the index's move: {f(rg['alpha'])} when the index is unchanged (t {f(rg['alpha_t'], 2)}), "
         f"{f(rg['per_pct'])} for each 1% the index moves (t {f(rg['per_pct_t'], 2)}); the move explains {rg['r2']:.0%} of the variation.",
         "", f"  {'Index over the trade':<20}{'Trades':>7}{'Before costs':>14}{'Market':>9}{'Beyond':>9}"]
    for x in d["by_move"]:
        L.append(f"  {x['move']:<20}{x['trades']:>7}{f(x['gross']):>14}{f(x['market']):>9}{f(x['excess']):>9}")
    L += ["", f"  {'Year':<8}{'Trades':>7}{'Index':>8}{'Before costs':>14}{'Market':>9}{'Beyond':>9}"]
    for x in d["by_year"]:
        L.append(f"  {x['year']:<8}{x['trades']:>7}{x['index']:>+8.0%}{f(x['gross']):>14}{f(x['market']):>9}{f(x['excess']):>9}")
    L += ["", "  The benchmark holds the entry delta unchanged to expiry and pays no costs; it measures exposure, it is not a tradable hedge."]
    if d.get("unmeasured"):
        L.append(f"  {d['unmeasured']} trades had no measurable delta (an implied volatility could not be found) and are left out.")
    return "\n".join(L)

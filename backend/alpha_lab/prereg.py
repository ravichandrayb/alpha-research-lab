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
from .data.options import mid_price
from .data.store import load_bars, load_snapshots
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


@dataclass
class Data:
    symbol: str
    fut: pd.DataFrame
    spot: pd.DataFrame
    snaps: pd.DataFrame
    cost_rt: float             # futures round trip at the current assumption, bps of notional (recomputed per trade date)
    slippage: float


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


def premium_sell(D: Data, p: dict) -> pd.DataFrame:
    """Iron condor on the nearest expiry, entered `sessions_before` weekdays before it. Short
    strikes one expected move (the at-the-money straddle) from the forward, long wings one more
    expected move out. Sold at the bid, bought at the ask, held to expiry, settled on the index's
    average over the last half hour. Returned as bps of the most the trade can lose."""
    S = D.snaps
    if S.empty:
        return _finish([])
    quoted = S.bid.gt(0) & S.ask.gt(0) & S.ask.ge(S.bid)
    traded = ~quoted & S.ltp.gt(0) & S.bid.isna() & S.ask.isna()
    half = np.maximum(ASSUMED_HALF[0], ASSUMED_HALF[1] * S.ltp)
    S = S.assign(assumed=traded, bid=S.bid.where(quoted, S.ltp - half), ask=S.ask.where(quoted, S.ltp + half))
    S = S[quoted | traded]                                    # no usable price, no trade
    spot = D.spot.close
    late = spot[spot.index.time >= time(15, 0)]
    settle = late.groupby(late.index.normalize()).mean()
    rows, skip = [], {}
    no = lambda why: skip.__setitem__(why, skip.get(why, 0) + 1)
    start = time.fromisoformat(p["entry"])
    for day, g in S.groupby(S.ts.dt.normalize()):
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
            no("Expiry not settled yet, or no index prices on expiry day")
            continue
        if ("mid", "CE") not in c or ("mid", "PE") not in c:
            no("Calls or puts missing")
            continue
        both = c.dropna()
        if both.empty:
            continue
        k0 = both.index[np.argmin(np.abs(both[("mid", "CE")] - both[("mid", "PE")]).to_numpy())]
        fwd = k0 + both.loc[k0, ("mid", "CE")] - both.loc[k0, ("mid", "PE")]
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
        qty = costs.lot_size(D.symbol, day.date())
        legs = [(q("bid", sc, "CE"), "SELL"), (q("bid", sp, "PE"), "SELL"), (q("ask", lc, "CE"), "BUY"), (q("ask", lp, "PE"), "BUY")]
        charges = sum(costs.option_order_cost(pr, qty, side, day.date()) for pr, side in legs)
        # Long legs that finish in the money are exercised; STT on exercise is approximated at the option sell rate.
        stt = costs._at(costs.SCHEDULE, exp.date())[2]
        charges += stt * qty * (max(x - lc, 0) + max(lp - x, 0))
        gross = (credit_mid - pay) / risk * 1e4
        net = (credit - pay - charges / qty) / risk * 1e4
        assumed = any(float(c.loc[k, ("assumed", r)]) > 0 for k, r in ((sc, "CE"), (sp, "PE"), (lc, "CE"), (lp, "PE")))
        rows.append({"day": day, "end": exp, "gross": gross, "cost": gross - net, "credit": credit, "width": width, "assumed_spread": assumed,
                     "short_call": sc, "short_put": sp, "settle": x, "position": -1})
    out = _finish(rows)
    out.attrs["skipped"] = skip
    return out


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


def register(session, symbol: str, key: str, params: dict | None = None, cfg: ResearchConfig | None = None) -> Registration:
    if key not in CATALOG:
        raise ValueError(f"Unknown hypothesis {key!r}. Known: {', '.join(CATALOG)}")
    cfg = cfg or ResearchConfig(symbol=symbol)
    params = {**CATALOG[key].params, **(params or {})}
    sig = signature(symbol, key, params)
    old = session.scalar(select(Registration).where(Registration.signature == sig))
    if old is not None:
        return old
    r = Registration(key=key, symbol=symbol, signature=sig, params=params, reason=CATALOG[key].reason,
                     registered_at=now_ist(), periods=_periods(session, symbol, cfg), result={})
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
    m, tt, k = daily_t(net, day)
    out.update(gross=float(t.gross.mean()), cost=float(t.cost.mean()), net=m, t=tt, days=k,
               p=float(norm.sf(tt)) if n >= 3 else 1.0, win=float((net > 0).mean()),
               worst=float(net.min()), worst_month=None)
    months = t.assign(m=pd.DatetimeIndex(t.day).strftime("%Y-%m")).groupby("m").net.sum()
    out["worst_month"] = {"month": months.idxmin(), "net": float(months.min())} if len(months) else None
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


def _gates(s: dict, q: float | None, cfg: ResearchConfig) -> dict:
    g = {"trades": (s["trades"] >= cfg.min_trades, f"{s['trades']} trades; at least {cfg.min_trades} needed.")}
    if s["trades"] == 0:
        return g
    g["significant"] = (q is not None and q <= cfg.validation_fdr and s["net"] > 0,
                        f"Net {s['net']:+.1f} after costs, t {s['t']:+.2f}; false-discovery rate {q:.3f} across every registration for this symbol.")
    g["stable"] = (s["blocks_positive"] >= 3 and (s.get("stability_p") is None or s["stability_p"] >= .10),
                   f"{s['blocks_positive']} of {BLOCKS} periods positive" + (f"; stability p {s['stability_p']:.2f}." if s.get("stability_p") is not None else "."))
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


def load_data(session, symbol: str, cfg: ResearchConfig, need_options: bool) -> Data:
    fut, spot = load_bars(session, symbol, "FUT"), load_bars(session, symbol, "SPOT")
    snaps = load_snapshots(session, symbol) if need_options else pd.DataFrame()
    return Data(symbol, fut, spot, snaps, 0.0, cfg.slippage_bps)


def run(session, symbol: str, cfg: ResearchConfig | None = None) -> dict:
    """Evaluate every registration for `symbol`. The holdout is opened at most once per registration."""
    cfg = cfg or ResearchConfig(symbol=symbol)
    regs = list(session.scalars(select(Registration).where(Registration.symbol == symbol).order_by(Registration.id)))
    if not regs:
        raise ValueError(f"Nothing is registered for {symbol}. Register a hypothesis first.")
    D = load_data(session, symbol, cfg, any(CATALOG[r.key].data == "options" for r in regs))
    allsess = sessions_of(D.fut.index)
    trades, dev = {}, {}
    for r in regs:
        trades[r.id] = CATALOG[r.key].fn(D, r.params)
        a, b = r.periods["development"]
        sess = allsess[(allsess >= np.datetime64(a)) & (allsess <= np.datetime64(b))]
        dev[r.id] = _summary(_slice(trades[r.id], a, b), sess, cfg, CATALOG[r.key].target)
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
        L += [f"{r['title']} ({r['key']}), registered {r['registered_at'][:10]}. {res.get('status', '')}",
              f"  Why it might work: {r['reason']}",
              f"  Settings, fixed: {json.dumps(r['params'])}. Results in {r['unit']}."]
        L.append(f"  Development {per['development'][0]} to {per['development'][1]}: {s.get('trades', 0)} trades"
                 + (f", gross {fx(s['gross'])}, costs {s['cost']:.1f}, net {fx(s['net'])} (t {fx(s['t'], 2)}), win rate {s['win']:.0%}, "
                    f"false-discovery rate {res['q']:.3f}" if s.get("trades") else ""))
        for k, g in res.get("gates", {}).items():
            L.append(f"    {'PASS' if g['passed'] else 'FAIL'}  {g['detail']}")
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
            L.append(f"  Risk: worst trade {fx(s['worst'])}; worst month {wm.get('month')} {fx(wm.get('net'))} in total.")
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

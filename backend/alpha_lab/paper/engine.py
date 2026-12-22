"""Paper trading. Nothing here can reach a broker: fills are written to our own database only.

Each completed bar is processed once, in order, with the same rule code the backtest used:
decide at the close, enter at the next open, leave at the open `horizon` bars later.
Anything missing, stale or out of order means HOLD.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
from sqlalchemy import select

from .. import costs
from ..config import BAR_MINUTES, PEER
from ..data.store import DataError, load_dataset, load_snapshots
from ..db import Decision, PaperPosition, Strategy, now_ist
from ..features.engine import compute
from ..strategy import spreads
from ..strategy.rules import feature_label, mask
from .decay import assess

BAR = timedelta(minutes=BAR_MINUTES)
HISTORY = timedelta(days=60)
FRESH = timedelta(minutes=10)          # data later than this counts as stale
ACT_WITHIN = timedelta(minutes=2)      # after this, the entry price has already moved on
LAST_FILL = (15, 25)                   # start of the session's final bar


class PaperError(ValueError):
    pass


def start(session, strategy_id: int, structure: str = "futures", at: datetime | None = None, demo: bool = False) -> Strategy:
    st = session.get(Strategy, strategy_id)
    if st is None:
        raise PaperError("Strategy not found")
    if st.status != "approved":
        raise PaperError(f"Only an approved strategy can start; this one is {st.status}.")
    if st.synthetic and not demo:
        raise PaperError("This strategy was found in simulated data. It can only be replayed as a demo.")
    if structure not in ("futures", "credit_spread", "debit_spread"):
        raise PaperError("Unknown structure")
    if structure != "futures" and not (st.spread_replay or {}).get(structure, {}).get("passed"):
        raise PaperError("This option spread did not pass its own replay on recorded quotes, so it cannot be used.")
    st.structure, st.status, st.paper_from = structure, "paper", at or now_ist()
    st.last_bar = st.paper_from - BAR
    session.commit()
    return st


def stop(session, strategy_id: int) -> Strategy:
    st = session.get(Strategy, strategy_id)
    if st is None:
        raise PaperError("Strategy not found")
    if st.status not in ("paper", "suspended", "approved"):
        raise PaperError(f"This strategy is already {st.status}.")
    st.status = "retired"
    for p in session.scalars(select(PaperPosition).where(PaperPosition.strategy_id == st.id, PaperPosition.status == "pending")):
        p.status, p.note = "cancelled", "Strategy stopped before entry."
    session.commit()
    return st


def _decide(session, st, ts, action, reason):
    last = session.scalar(select(Decision).where(Decision.strategy_id == st.id).order_by(Decision.id.desc()).limit(1))
    if last and last.action == action == "HOLD" and last.reason == reason:
        last.ts = ts                    # keep one row per run of identical HOLDs
    else:
        session.add(Decision(strategy_id=st.id, ts=ts, action=action, reason=reason))
    session.flush()


def process(session, st: Strategy, now: datetime, live: bool = True) -> int:
    """Handle every bar completed since the last call. Returns how many were processed."""
    if st.status not in ("paper", "suspended"):
        return 0
    begin = (st.last_bar or st.paper_from) - HISTORY
    try:
        ds = load_dataset(session, st.symbol, PEER[st.symbol], begin, now - BAR)
    except DataError as e:
        _decide(session, st, now, "HOLD", str(e))
        session.commit()
        return 0
    if live and ds.synthetic:
        _decide(session, st, now, "HOLD", "The database holds simulated data.")
        session.commit()
        return 0
    todo = ds.fut.index[ds.fut.index > (st.last_bar or st.paper_from)]
    if not len(todo):
        if live and now - ds.fut.index[-1] > BAR + FRESH:
            _decide(session, st, now, "HOLD", f"Market data is stale: the last bar is {ds.fut.index[-1]:%d %b %H:%M}.")
            session.commit()
        return 0
    feats = compute(ds)
    signal = pd.Series(mask(st.rule, feats), index=feats.index)
    needed = sorted({f for t in st.rule["terms"] for f in (t["model"]["features"] if "state" in t else [t["f"]])})
    snaps = load_snapshots(session, st.symbol, todo[0] - BAR * 4, now) if st.structure != "futures" else None
    for ts in todo:
        _step(session, st, ts, ds, feats, signal, needed, snaps, now, live)
        st.last_bar = ts.to_pydatetime()
        if st.status not in ("paper", "suspended"):
            break
    session.commit()
    return len(todo)


def _step(session, st, ts, ds, feats, signal, needed, snaps, now, live):
    bar = ds.fut.loc[ts]
    pos = session.scalar(select(PaperPosition).where(PaperPosition.strategy_id == st.id, PaperPosition.status.in_(["pending", "open"])))
    if pos and pos.status == "pending":
        if pos.entry_due == ts:
            _enter(session, st, pos, ts, bar, ds, snaps)
        elif pos.entry_due < ts:
            pos.status, pos.note = "cancelled", "The entry bar never arrived."
        if pos.status == "cancelled":
            pos = None
    if pos and pos.status == "open" and pos.exit_due <= ts:
        if _exit(session, st, pos, ts, bar, snaps, feats):
            pos = None
            _check_decay(session, st)
    session.flush()

    if st.status == "suspended":
        return _decide(session, st, ts, "HOLD", "Suspended: the edge has decayed.")
    if pos:
        return _decide(session, st, ts, "HOLD", "Already in a position.")
    prev = ds.fut.index[ds.fut.index < ts]
    if len(prev) and prev[-1].date() == ts.date() and ts - prev[-1] != BAR:
        return _decide(session, st, ts, "HOLD", "A bar is missing just before this one.")
    missing = [f for f in needed if f not in feats or pd.isna(feats.at[ts, f])]
    if missing:
        return _decide(session, st, ts, "HOLD", f"No valid value for {feature_label(missing[0])}.")
    if not signal[ts]:
        return _decide(session, st, ts, "HOLD", "Conditions not met.")
    entry = ts.to_pydatetime() + BAR
    leave = entry + BAR * st.rule["horizon"]
    if leave.date() != entry.date() or (leave.hour, leave.minute) > LAST_FILL:
        return _decide(session, st, ts, "HOLD", "Too late in the session to complete the trade.")
    if live and now - entry > ACT_WITHIN:
        return _decide(session, st, ts, "HOLD", "The signal was seen too late to act on.")
    d = st.rule["direction"]
    qty = costs.lot_size(st.symbol, ts.date()) * st.rule["costs"]["lots"]
    session.add(PaperPosition(strategy_id=st.id, status="pending", direction=d, signal_ts=ts.to_pydatetime(), entry_due=entry, exit_due=leave, qty=qty))
    _decide(session, st, ts, "BUY" if d > 0 else "SELL", "All conditions met. Paper entry at the next bar's open.")


def _enter(session, st, pos, ts, bar, ds, snaps):
    if st.structure == "futures":
        pos.status, pos.entry_ts, pos.entry_price = "open", ts.to_pydatetime(), float(bar.open)
        return
    q = spreads.latest_quotes(snaps, ts)
    ref = float(ds.fut.close.loc[pd.Timestamp(pos.signal_ts)])
    legs = spreads.build(q, ref, pos.direction, st.structure, st.symbol, ts.date(), st.rule["costs"]["lots"]) if q is not None else None
    px = spreads.fill(legs, q, closing=False) if legs else None
    if px is None:
        pos.status, pos.note = "cancelled", "No fresh two-sided option quotes at entry."
        return
    pos.legs = [{**l, "entry": p} for l, p in zip(legs, px)]
    pos.status, pos.entry_ts, pos.entry_price = "open", ts.to_pydatetime(), ref


def _quoted_half(session, symbol, at) -> float | None:
    """Quoted half-spread from the recorded quote nearest `at`, if one is within 3 minutes."""
    from ..db import FutureQuote
    at = pd.Timestamp(at).to_pydatetime()
    q = session.scalars(select(FutureQuote).where(FutureQuote.symbol == symbol, FutureQuote.ts >= at - timedelta(minutes=3),
                                                  FutureQuote.ts <= at + timedelta(minutes=3))).all()
    q = [x for x in q if x.bid and x.ask and x.ask >= x.bid]
    if not q:
        return None
    x = min(q, key=lambda x: abs(x.ts - at))
    return (x.ask - x.bid) / ((x.ask + x.bid) / 2) * 1e4 / 2


def _model(session, st, feats):
    from ..config import ResearchConfig
    from ..execution import CostModel
    c = st.rule["costs"]
    cfg = ResearchConfig(symbol=st.symbol, slippage_bps=c["slippage_bps"], lots=c["lots"], cost_mode=c["mode"],
                         spread_source=c.get("spread_source", "assumed"), impact_bps=c.get("impact_bps", 0.25))
    return CostModel.from_db(session, st.symbol, cfg, now_ist().date(), feats)


def _exit(session, st, pos, ts, bar, snaps, feats=None) -> bool:
    on = ts.date()
    if st.structure == "futures":
        import math
        from ..execution import vol_regime
        c = st.rule["costs"]
        gross = pos.direction * math.log(bar.open / pos.entry_price) * 1e4
        model = _model(session, st, feats)
        when = None if c["mode"] == "current" else [on]
        fixed = float(model.fixed([pos.entry_price], when)[0])
        pos.entry_spread_bps = _quoted_half(session, st.symbol, pos.entry_ts)
        pos.exit_spread_bps = _quoted_half(session, st.symbol, ts)
        if model.measured:
            # The quote actually recorded at that moment if there is one, else the measured median for that time and regime.
            reg = [-1]
            if feats is not None and model.vol_cuts is not None and pd.Timestamp(pos.signal_ts) in feats.index:
                reg = vol_regime(feats["vol_level"].loc[[pd.Timestamp(pos.signal_ts)]], model.vol_cuts)
            side = lambda quoted, at: (quoted + c.get("impact_bps", 0.25)) if quoted is not None else float(model.half_spread([at], reg)[0])
            var = side(pos.entry_spread_bps, pos.entry_ts) + side(pos.exit_spread_bps, ts)
        else:
            var = 2 * c["slippage_bps"]
        cost = fixed + var
        pos.cost_bps = cost
        pos.gross_bps, pos.net_bps = gross, gross - cost
        pos.net_rupees = pos.net_bps / 1e4 * pos.entry_price * pos.qty
        pos.exit_price = float(bar.open)
    else:
        q = spreads.latest_quotes(snaps, ts)
        px = spreads.fill(pos.legs, q, closing=True) if q is not None and q.ts.iloc[0] > pos.entry_ts else None
        if px is None:
            pos.note = "Waiting for fresh option quotes to exit."
            return False
        r = spreads.pnl(pos.legs, [l["entry"] for l in pos.legs], px, on)
        notional = pos.entry_price * pos.qty
        pos.legs = [{**l, "exit": p} for l, p in zip(pos.legs, px)]
        pos.net_rupees, pos.gross_bps, pos.net_bps = r["net"], r["gross"] / notional * 1e4, r["net"] / notional * 1e4
        pos.exit_price = float(bar.open)
    pos.status, pos.exit_ts = "closed", ts.to_pydatetime()
    if pos.exit_due < pos.exit_ts:
        pos.note = "Closed late: the planned exit bar was missing."
    session.flush()
    return True


def _check_decay(session, st):
    nets = list(session.scalars(select(PaperPosition.net_bps).where(
        PaperPosition.strategy_id == st.id, PaperPosition.status == "closed").order_by(PaperPosition.exit_ts)))
    expected = st.expectancy
    if st.structure != "futures":
        # Judge a spread against its own replay, not against the futures result.
        rep = st.spread_replay[st.structure]
        pos = session.scalar(select(PaperPosition).where(PaperPosition.strategy_id == st.id, PaperPosition.status == "closed").limit(1))
        expected = {**expected, "net": rep["net_rupees"] / (pos.entry_price * pos.qty) * 1e4}
    st.decay = assess(nets, expected)
    if st.decay["status"] == "decayed":
        st.status = "suspended"


def tick(sessions, now: datetime | None = None, live: bool = True) -> dict:
    """Advance every running strategy. One failing strategy never stops the others."""
    now, out = now or now_ist(), {}
    with sessions() as s:
        ids = list(s.scalars(select(Strategy.id).where(Strategy.status.in_(["paper", "suspended"]))))
    for i in ids:
        with sessions() as s:
            try:
                out[i] = process(s, s.get(Strategy, i), now, live)
            except Exception as e:                       # fail safe: record a HOLD and carry on
                s.rollback()
                _decide(s, s.get(Strategy, i), now, "HOLD", f"Evaluation failed ({type(e).__name__}).")
                s.commit()
                out[i] = f"error: {e}"
    return out


def current_action(session, st: Strategy, now: datetime | None = None) -> dict:
    """What the dashboard shows. A decision that is no longer fresh is always HOLD."""
    now = now or now_ist()
    d = session.scalar(select(Decision).where(Decision.strategy_id == st.id).order_by(Decision.id.desc()).limit(1))
    if st.status != "paper":
        return {"action": "HOLD", "reason": f"Strategy is {st.status}.", "ts": None}
    if d is None:
        return {"action": "HOLD", "reason": "No evaluation yet.", "ts": None}
    if now - d.ts > BAR + FRESH:
        return {"action": "HOLD", "reason": f"Last evaluation was {d.ts:%d %b %H:%M}; market data is stale or the market is closed.", "ts": d.ts}
    return {"action": d.action, "reason": d.reason, "ts": d.ts}

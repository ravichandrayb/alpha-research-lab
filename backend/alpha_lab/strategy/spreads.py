"""Defined-risk option structures. A short option is never allowed without a long one covering it."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from ..costs import lot_size, option_order_cost

MAX_AGE = pd.Timedelta(minutes=15)


class RiskError(ValueError):
    pass


def assert_defined_risk(legs: list[dict]) -> None:
    """Every short leg needs a long leg: same right, same expiry, at least the same quantity."""
    if not legs:
        raise RiskError("No legs")
    for l in legs:
        if l["side"] not in ("BUY", "SELL") or l["qty"] <= 0:
            raise RiskError("Bad leg")
    for key in {(l["right"], l["expiry"]) for l in legs}:
        same = [l for l in legs if (l["right"], l["expiry"]) == key]
        short = sum(l["qty"] for l in same if l["side"] == "SELL")
        long = sum(l["qty"] for l in same if l["side"] == "BUY")
        if short > long:
            raise RiskError(f"Uncovered short {key[0]}: selling {short}, holding {long}. Only defined-risk spreads are allowed.")


def latest_quotes(snaps: pd.DataFrame, at: pd.Timestamp) -> pd.DataFrame | None:
    """The newest chain at or before `at`, or None if it is older than 15 minutes."""
    ts = snaps["ts"].to_numpy()
    i = np.searchsorted(ts, np.datetime64(at), "right")
    if i == 0 or at - pd.Timestamp(ts[i - 1]) > MAX_AGE:
        return None
    return snaps.iloc[np.searchsorted(ts, ts[i - 1], "left"):i]


def build(quotes: pd.DataFrame, ref: float, direction: int, structure: str, symbol: str, on: date, lots=1, width_steps=2) -> list[dict] | None:
    """At-the-money vertical in the direction of the signal, nearest expiry with at least a day left."""
    exp = sorted(e for e in quotes.expiry.unique() if e > on)
    if not exp:
        return None
    q = quotes[quotes.expiry == exp[0]]
    right = {("credit_spread", 1): "PE", ("credit_spread", -1): "CE", ("debit_spread", 1): "CE", ("debit_spread", -1): "PE"}[structure, direction]
    strikes = np.sort(q[q.right == right].strike.unique())
    if len(strikes) < width_steps + 1:
        return None
    a = int(np.abs(strikes - ref).argmin())
    b = a + width_steps * (1 if right == "CE" else -1)      # further out of the money
    if not 0 <= b < len(strikes):
        return None
    qty = lot_size(symbol, on) * lots
    leg = lambda side, k: {"side": side, "right": right, "strike": float(k), "expiry": exp[0].isoformat(), "qty": qty}
    near, far = ("SELL", "BUY") if structure == "credit_spread" else ("BUY", "SELL")
    legs = [leg(near, strikes[a]), leg(far, strikes[b])]
    assert_defined_risk(legs)
    return legs


def fill(legs: list[dict], quotes: pd.DataFrame, closing: bool) -> list[float] | None:
    """Buy at the ask, sell at the bid. None if any leg lacks a two-sided quote."""
    out = []
    for l in legs:
        m = quotes[(quotes.strike == l["strike"]) & (quotes.right == l["right"]) & (quotes.expiry == date.fromisoformat(l["expiry"]))]
        if m.empty:
            return None
        buying = (l["side"] == "BUY") != closing
        row = m.iloc[0]
        if not (row.bid > 0 and row.ask > 0):
            return None
        out.append(float(row.ask if buying else row.bid))
    return out


def pnl(legs, entry, exit_, on: date) -> dict:
    """Rupee result of a closed spread after all charges."""
    gross = sum((x - e) * l["qty"] * (1 if l["side"] == "BUY" else -1) for l, e, x in zip(legs, entry, exit_))
    cost = 0.0
    for l, e, x in zip(legs, entry, exit_):
        cost += option_order_cost(e, l["qty"], l["side"], on)
        cost += option_order_cost(x, l["qty"], "SELL" if l["side"] == "BUY" else "BUY", on)
    return {"gross": gross, "cost": cost, "net": gross - cost}


def replay(trade_ts, direction, horizon, fut: pd.DataFrame, snaps: pd.DataFrame, symbol: str, today: date, lots=1) -> dict:
    """Re-run the out-of-sample signals through real option quotes. A futures edge does not
    automatically survive option spreads and four orders, so this is checked separately."""
    out = {}
    bar = pd.Timedelta(minutes=5)
    for structure in ("credit_spread", "debit_spread"):
        nets, skipped = [], 0
        for t in pd.DatetimeIndex(trade_ts):
            ein, eout = t + bar, t + bar * (1 + horizon)
            q1, q2 = latest_quotes(snaps, ein), latest_quotes(snaps, eout)
            # The exit must use a quote taken after entry, or it would close at the entry price.
            if q1 is None or q2 is None or q2.ts.iloc[0] <= q1.ts.iloc[0]:
                skipped += 1
                continue
            legs = build(q1, float(fut.close.loc[t]), direction, structure, symbol, t.date(), lots)
            a = fill(legs, q1, False) if legs else None
            b = fill(legs, q2, True) if legs else None
            if a is None or b is None:
                skipped += 1
                continue
            nets.append(pnl(legs, a, b, today)["net"])
        out[structure] = {"trades": len(nets), "skipped": skipped, "net_rupees": float(np.mean(nets)) if nets else None,
                          "win_rate": float(np.mean(np.array(nets) > 0)) if nets else None,
                          "passed": bool(len(nets) >= 40 and np.mean(nets) > 0 and np.mean(nets) / (np.std(nets) / np.sqrt(len(nets)) + 1e-9) > 1.64)}
    return out

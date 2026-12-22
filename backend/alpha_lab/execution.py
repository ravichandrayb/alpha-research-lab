"""Execution cost of one futures round trip, with the bid-ask spread measured where possible.

    cost = fixed charges            (statutory + brokerage, on entry notional; see costs.py)
         + half-spread at entry     (paid crossing the spread to buy or sell)
         + half-spread at exit
         + market impact, each side (only when the spread is measured)

`slippage_bps` (per side) has always meant half the spread PLUS impact. While the spread is
unmeasured it stands in for both, and no impact is added on top. Once enough quotes are
recorded, the measured half-spread for that time of day and volatility regime replaces it and
`impact_bps` is added separately, so the spread is never counted twice.

Quotes are sampled about twice per 5-minute bar. That is a proxy for the spread a trade meets:
it can miss brief widening between samples.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from sqlalchemy import select

from . import costs
from .db import FutureQuote

BUCKET_MIN = 30
MIN_CELL = 20


def bucket(ts) -> np.ndarray:
    """30-minute slot of the session: 0 is 09:15-09:45, 12 is 15:15-15:30."""
    t = pd.DatetimeIndex(ts)
    return np.clip(((t.hour * 60 + t.minute) - (9 * 60 + 15)) // BUCKET_MIN, 0, 12).to_numpy()


def bucket_label(b: int) -> str:
    a = 9 * 60 + 15 + b * BUCKET_MIN
    z = min(a + BUCKET_MIN, 15 * 60 + 30)
    return f"{a // 60:02d}:{a % 60:02d}-{z // 60:02d}:{z % 60:02d}"


def load_quotes(session, symbol: str) -> pd.DataFrame:
    rows = session.execute(select(FutureQuote.ts, FutureQuote.bid, FutureQuote.ask).where(FutureQuote.symbol == symbol)
                           .order_by(FutureQuote.ts)).all()
    q = pd.DataFrame(rows, columns=["ts", "bid", "ask"])
    if q.empty:
        return q.assign(mid=[], spread_bps=[], half_bps=[])
    q["ts"] = pd.to_datetime(q.ts)
    q[["bid", "ask"]] = q[["bid", "ask"]].astype(float)
    q = q[(q.bid > 0) & (q.ask >= q.bid)]
    q["mid"] = (q.bid + q.ask) / 2
    q["spread_bps"] = (q.ask - q.bid) / q.mid * 1e4          # full quoted spread
    q["half_bps"] = q.spread_bps / 2                          # what one crossing costs
    return q.reset_index(drop=True)


def vol_regime(levels: pd.Series, cuts) -> np.ndarray:
    """0 calm, 1 normal, 2 volatile; -1 where the level is unknown."""
    x = levels.to_numpy(float)
    out = np.searchsorted(np.asarray(cuts), x).astype(int)
    out[np.isnan(x)] = -1
    return out


@dataclass
class SpreadTable:
    """Median half-spread by time of day and volatility regime, from recorded quotes."""
    cells: dict
    buckets: dict
    overall: float
    quotes: int
    sessions: int

    @classmethod
    def build(cls, q: pd.DataFrame, regime: np.ndarray) -> "SpreadTable | None":
        if q.empty:
            return None
        b = bucket(q.ts)
        df = pd.DataFrame({"b": b, "r": regime, "h": q.half_bps.to_numpy()})
        cells = {(int(k[0]), int(k[1])): float(g.h.median()) for k, g in df[df.r >= 0].groupby(["b", "r"]) if len(g) >= MIN_CELL}
        buckets = {int(k): float(g.h.median()) for k, g in df.groupby("b") if len(g) >= MIN_CELL}
        return cls(cells, buckets, float(df.h.median()), len(df), int(q.ts.dt.normalize().nunique()))

    def half(self, ts, regime) -> np.ndarray:
        b = bucket(ts)
        r = np.asarray(regime)
        return np.array([self.cells.get((int(x), int(y)), self.buckets.get(int(x), self.overall)) for x, y in zip(b, r)])


class CostModel:
    def __init__(self, symbol: str, cfg, today: date, table: SpreadTable | None = None, vol_cuts=None):
        self.symbol, self.cfg, self.today, self.vol_cuts = symbol, cfg, today, vol_cuts
        enough = table is not None and table.quotes >= cfg.min_quotes and table.sessions >= cfg.min_quote_sessions
        if cfg.spread_source == "measured" and table is None:
            raise ValueError("spread_source is 'measured' but no futures quotes are recorded for " + symbol)
        self.measured = cfg.spread_source == "measured" or (cfg.spread_source == "auto" and enough)
        self.table = table if self.measured else None

    @classmethod
    def from_db(cls, session, symbol, cfg, today, feats: pd.DataFrame | None = None):
        q = load_quotes(session, symbol)
        cuts = None
        if feats is not None and "vol_level" in feats:
            cuts = feats["vol_level"].quantile([1 / 3, 2 / 3]).to_numpy()
        if q.empty:
            return cls(symbol, cfg, today, None, cuts)
        reg = np.full(len(q), -1)
        if feats is not None and cuts is not None:
            lvl = feats["vol_level"].reindex(q.ts.dt.floor("5min")).set_axis(q.index)
            reg = vol_regime(lvl, cuts)
        return cls(symbol, cfg, today, SpreadTable.build(q, reg), cuts)

    def fixed(self, price: np.ndarray, days=None) -> np.ndarray:
        """Statutory charges and brokerage, in bps of entry notional."""
        cfg = self.cfg
        fixed = lambda p, d: (lambda b: b["statutory"] + b["brokerage"])(costs.futures_breakdown(p, self.symbol, d, cfg.lots, 0.0))
        price = np.asarray(price, float)
        if cfg.cost_mode == "current" or days is None:
            lo, hi = np.nanmin(price), np.nanmax(price) + 1
            grid = np.linspace(lo, hi, 50)
            return np.interp(price, grid, [fixed(p, self.today) for p in grid])
        return np.array([fixed(p, d) for p, d in zip(price, days)])

    def half_spread(self, ts, regime) -> np.ndarray:
        """Per-side crossing cost: measured half-spread plus impact, or the assumed slippage."""
        if not self.measured:
            return np.full(len(ts), self.cfg.slippage_bps)
        return self.table.half(ts, regime) + self.cfg.impact_bps

    def round_trip(self, fut: pd.DataFrame, feats: pd.DataFrame | None, horizon: int, delay: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """(total, spread-and-impact part) per signal bar, entering `delay` bars later and leaving `horizon` after that."""
        n = len(fut)
        idx = fut.index
        entry = idx[np.minimum(np.arange(n) + delay, n - 1)]
        leave = idx[np.minimum(np.arange(n) + delay + horizon, n - 1)]
        reg = vol_regime(feats["vol_level"].reindex(idx), self.vol_cuts) if self.measured and feats is not None and self.vol_cuts is not None \
            else np.full(n, -1)
        var = self.half_spread(entry, reg) + self.half_spread(leave, reg)
        fixed = self.fixed(fut.close.to_numpy(), None if self.cfg.cost_mode == "current" else idx.date)
        return fixed + var, var

    def describe(self) -> dict:
        t = self.table
        return {"source": "measured" if self.measured else "assumed", "assumed_per_side": self.cfg.slippage_bps,
                "impact_per_side": self.cfg.impact_bps if self.measured else None,
                "quotes": t.quotes if t else 0, "sessions": t.sessions if t else 0, "median_half_spread": t.overall if t else None}

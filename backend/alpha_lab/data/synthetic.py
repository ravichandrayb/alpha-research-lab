"""Simulated markets for testing the engine. Never evidence about real markets.

`edge_bps=0` gives a market with nothing to find: the engine must come back empty-handed.
`edge_bps>0` plants one known effect: after a sharp fall on shrinking volume and rising
futures OI, price drifts up over the next 30 minutes. The engine should find it.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from .options import black76, years_to_expiry
from .store import save_bars, save_snapshots

BASE = {"NIFTY": (24000.0, 50, 0.85), "BANKNIFTY": (52000.0, 100, 1.05), "FINNIFTY": (25000.0, 50, 1.0)}


def _last_tuesday(y, m) -> date:
    d = date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - 1) % 7)


def month_expiry(d: date, k: int = 0) -> date:
    y, m = d.year, d.month
    if d > _last_tuesday(y, m):
        k += 1
    m += k
    y, m = y + (m - 1) // 12, (m - 1) % 12 + 1
    return _last_tuesday(y, m)


def simulate(symbols=("BANKNIFTY", "NIFTY"), sessions=500, seed=1, edge_bps=0.0, end="2026-12-18", options=True):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(end=end, periods=sessions)
    n = 75
    # Shared volatility regime (calm, normal, stressed) and shared market return.
    P = np.array([[.95, .05, 0], [.03, .94, .03], [0, .10, .90]])
    state, regimes = 1, []
    for _ in days:
        state = rng.choice(3, p=P[state])
        regimes.append(state)
    day_vol = np.array([0.09, 0.14, 0.24])[regimes] * np.exp(rng.normal(0, .12, sessions))
    ushape = 1 + 0.9 * (np.abs(np.linspace(-1, 1, n)) ** 3)
    market = rng.standard_t(5, (sessions, n)) / np.sqrt(5 / 3)

    bars, snaps = [], []
    for si, sym in enumerate(symbols):
        px, step, beta = BASE[sym]
        oi, planted = 2.0e6, 0.0
        own = rng.standard_t(5, (sessions, n)) / np.sqrt(5 / 3)
        vol_noise = rng.normal(0, .30, (sessions, n))
        oi_noise = rng.normal(0, .0025, (sessions, n))
        for d, day in enumerate(days):
            sd = beta * day_vol[d] / np.sqrt(252 * n) * ushape / ushape.mean()
            z = 0.85 * market[d] + np.sqrt(1 - .85 ** 2) * own[d]
            # The overnight gap gives back the previous day's planted drift, so price stays realistic
            # while the intraday effect (the only part a trade can hold) is untouched.
            px *= np.exp(rng.normal(0, day_vol[d] / np.sqrt(252) * .5) - planted)
            planted = 0.0
            exp = month_expiry(day.date())
            if d and exp != month_expiry(days[d - 1].date()):
                oi = 2.0e6
            drift_left, drift = 0, 0.0
            r, v, o = np.zeros(n), np.zeros(n), np.zeros(n)
            opens, closes, prev = np.zeros(n), np.zeros(n), px
            for i in range(n):
                r[i] = z[i] * sd[i] + (drift if drift_left > 0 else 0)
                planted += drift if drift_left > 0 else 0
                drift_left -= 1
                v[i] = 9e4 * ushape[i] * np.exp(vol_noise[d, i] + .25 * min(abs(z[i]), 3) - .2)
                oi *= np.exp(oi_noise[d, i])
                o[i] = oi
                opens[i], closes[i] = prev, prev * np.exp(r[i])
                prev = closes[i]
                if edge_bps and i >= 12 and drift_left <= 0:
                    move = r[i - 5:i + 1].sum() / (sd[i] * np.sqrt(6))
                    shrinking = v[i - 2:i + 1].mean() < .95 * v[i - 5:i - 2].mean()
                    if move < -1.0 and shrinking and o[i] > o[i - 6]:
                        drift, drift_left = edge_bps / 1e4 / 6, 6
            px = prev
            wick = np.abs(rng.normal(0, .4, (2, n))) * sd
            ts = day + pd.Timedelta(hours=9, minutes=15) + pd.to_timedelta(np.arange(n) * 5, unit="min")
            carry = np.exp(.065 * max((exp - day.date()).days, 0) / 365)
            hi, lo = np.maximum(opens, closes) * np.exp(wick[0]), np.minimum(opens, closes) * np.exp(-wick[1])
            fut = pd.DataFrame({"symbol": sym, "kind": "FUT", "ts": ts, "expiry": exp, "open": opens, "high": hi,
                                "low": lo, "close": closes, "volume": v.round(), "oi": o.round(), "source": "synthetic"})
            basis = carry * np.exp(rng.normal(0, 1.0e-4, n))
            spot = fut.assign(kind="SPOT", expiry=None, volume=np.nan, oi=np.nan)
            for c in ("open", "high", "low", "close"):
                spot[c] = fut[c] / carry
            spot["close"] = (closes / basis).clip(spot.low, spot.high)
            bars += [fut, spot]
            if options and si == 0:
                snaps.append(_chain(rng, sym, step, day, ts[2::3] + pd.Timedelta(minutes=5), closes[2::3], day_vol[d] * beta))
    return pd.concat(bars, ignore_index=True), (pd.concat(snaps, ignore_index=True) if snaps else pd.DataFrame())


def _chain(rng, sym, step, day, times, fwd, vol):
    frames = []
    atm_vol = vol * 1.08 * np.exp(rng.normal(0, .02, len(times)))
    for k, bump in ((0, 1.0), (1, 1.02)):
        exp = month_expiry(day.date(), k)
        width = step * 3
        off = np.arange(-4, 5) * width
        K = (np.round(fwd / width) * width)[:, None] + off[None, :]
        T = np.repeat(np.asarray(times)[:, None], len(off), 1)
        F = np.repeat(np.asarray(fwd)[:, None], len(off), 1)
        t = years_to_expiry(pd.Series(T.ravel()), pd.Series([exp] * T.size)).to_numpy()
        m = np.log(K / F).ravel()
        iv = np.repeat(atm_vol[:, None], len(off), 1).ravel() * bump * np.clip(1 - 1.2 * m + 8 * m ** 2, .5, 2)
        for right in ("CE", "PE"):
            p = np.maximum(black76(F.ravel(), K.ravel(), np.maximum(t, 1e-6), iv, right == "CE"), .05)
            half = np.maximum(.05, p * .004)
            dist = np.exp(-(m / .02) ** 2)
            frames.append(pd.DataFrame({
                "symbol": sym, "ts": T.ravel(), "expiry": exp, "strike": K.ravel(), "right": right,
                "ltp": p.round(2), "bid": np.maximum(p - half, .05).round(2), "ask": (p + half).round(2), "iv": np.nan,
                "oi": (1e5 * dist * np.exp(rng.normal(0, .2, p.size))).round(),
                "volume": (3e4 * dist * np.exp(rng.normal(0, .3, p.size))).round(), "source": "synthetic"}))
    return pd.concat(frames, ignore_index=True)


def store(session, **kw) -> dict:
    bars, snaps = simulate(**kw)
    out = {"bars": save_bars(session, bars)}
    if len(snaps):
        out["options"] = save_snapshots(session, snaps)
    return out

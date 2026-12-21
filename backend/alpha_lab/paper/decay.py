"""Watches whether a paper-traded edge is still there.

A CUSUM of log-likelihood ratios weighs "the edge is gone" against "the edge is as validated"
after every trade. An alarm at ln(1000) means a healthy strategy is suspended by mistake about
once per 1,000 trades or less often. Weak edges need more trades to condemn, which is unavoidable.
"""
from __future__ import annotations

import math

import numpy as np

ALARM, WARN = math.log(1000), 4.0
MIN_TRADES = 10


def assess(net_bps: list[float], expectancy: dict) -> dict:
    x = np.asarray(net_bps, float)
    mu, sd, n = float(expectancy["net"]), max(float(expectancy["std"]), 1e-6), len(x)
    path, s = [], 0.0
    for v in x:
        s = max(0.0, s + mu * (mu / 2 - v) / sd ** 2)
        path.append(round(s, 3))
    out = {"trades": n, "expected": mu, "live": float(x.mean()) if n else None, "recent": float(x[-20:].mean()) if n else None,
           "cusum": path, "alarm": ALARM, "warn": WARN}
    upper = x.mean() + 1.64 * x.std(ddof=1) / np.sqrt(n) if n >= 30 else np.inf
    if max(path, default=0) >= ALARM or upper < 0:
        out.update(status="decayed", reason="Results have stayed well below what was validated. The strategy is suspended.")
    elif n < MIN_TRADES:
        out.update(status="collecting", reason=f"{n} of {MIN_TRADES} paper trades needed before judging.")
    elif s >= WARN or out["recent"] < 0:
        out.update(status="watch", reason="Recent results are weaker than validated.")
    else:
        out.update(status="healthy", reason="Results are in line with validation.")
    return out

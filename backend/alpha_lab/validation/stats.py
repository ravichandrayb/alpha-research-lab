"""Statistics that respect how trades cluster: outcomes on the same day are not independent."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm, t as student


def daily_t(values: np.ndarray, day: np.ndarray) -> tuple[float, float, int]:
    """Mean per trade, its t-statistic and the number of days, treating each day as one cluster."""
    if len(values) == 0:
        return 0.0, 0.0, 0
    _, inv = np.unique(day, return_inverse=True)
    s, c = np.bincount(inv, values), np.bincount(inv)
    m = values.mean()
    k = len(s)
    if k < 3:
        return float(m), 0.0, k
    se = np.sqrt(((s - m * c) ** 2).sum() * k / (k - 1)) / len(values)
    return float(m), float(m / se) if se > 0 else 0.0, k


def p_greater(tstat: float, days: int) -> float:
    """One-sided p-value that the true mean is above zero."""
    return float(student.sf(tstat, max(days - 1, 1))) if days >= 3 else 1.0


def bootstrap_mean(values: np.ndarray, day: np.ndarray, n: int, seed: int, level: float = .90) -> dict:
    """Day-block bootstrap interval for mean outcome per trade."""
    if len(values) == 0:
        return {"low": None, "high": None}
    rng = np.random.default_rng(seed)
    _, inv = np.unique(day, return_inverse=True)
    s, c = np.bincount(inv, values), np.bincount(inv)
    pick = rng.integers(0, len(s), (n, len(s)))
    means = s[pick].sum(axis=1) / c[pick].sum(axis=1)
    a = (1 - level) / 2
    return {"low": float(np.quantile(means, a)), "high": float(np.quantile(means, 1 - a)), "level": level}


def benjamini_hochberg(p: np.ndarray, total: int | None = None) -> np.ndarray:
    """Adjusted p-values (false discovery rate). `total` counts tests that are not listed in `p`."""
    p = np.asarray(p, float)
    m = max(total or len(p), len(p))
    order = np.argsort(p)
    adj = p[order] * m / np.arange(1, len(p) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1].clip(max=1)
    out = np.empty(len(p))
    out[order] = adj
    return out


def summary(net: np.ndarray, gross: np.ndarray, day: np.ndarray, n_sessions: int) -> dict:
    """All returns in basis points of notional."""
    if len(net) == 0:
        return {"trades": 0, "days": 0, "net": None, "gross": None, "t": None, "p": 1.0, "win_rate": None, "gross_t": None, "gross_p": 1.0, "cost": None,
                "sharpe": None, "max_drawdown": None, "total": 0.0, "profit_factor": None}
    m, t, k = daily_t(net, day)
    _, tg, _ = daily_t(gross, day)
    _, inv = np.unique(day, return_inverse=True)
    daily = np.zeros(max(n_sessions, k))
    daily[:k] = np.bincount(inv, net)
    eq = np.cumsum(net)
    dd = float((np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq]).max())
    loss = -net[net < 0].sum()
    return {"trades": int(len(net)), "days": int(k), "net": float(m), "gross": float(gross.mean()), "t": float(t),
            "gross_t": float(tg), "gross_p": p_greater(tg, k), "cost": float((gross - net).mean()),
            "p": p_greater(t, k), "win_rate": float((net > 0).mean()),
            "sharpe": float(daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else None,
            "max_drawdown": dd, "total": float(net.sum()),
            "profit_factor": float(net[net > 0].sum() / loss) if loss > 0 else None}


def normal_sf(x):
    return norm.sf(x)

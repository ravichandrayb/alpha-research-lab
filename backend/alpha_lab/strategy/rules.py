"""The one definition of a trading rule, shared by discovery, validation and paper trading.

A hypothesis is a set of conditions that must all hold, a direction and a holding period.
Conditions are stored as quantile ranges ("lowest third of 6-bar return"), so each
walk-forward step can re-learn the actual cut-off from its own past.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from ..config import BAR_MINUTES
from ..data.store import BAR
from ..discovery.states import predict_states
from ..features.engine import module_of

WORDS = {
    "ret": "return", "oi": "OI", "iv": "IV", "pcr": "PCR", "tod": "vs same time of day", "vs": "vs", "z": "z-score",
    "ce": "call", "pe": "put", "rel": "", "opt": "option", "vol": "volatility", "corr": "correlation", "dte": "days to expiry",
}


SPECIAL = {"oi_price_agree": "OI and price moving together", "rel_gap": "Lag behind related index", "rel_lead": "Related index leads by",
           "opt_theta_vs_move": "Option decay vs typical move", "price_position": "Price position in range"}


def feature_label(name: str) -> str:
    parts = name.split("_")
    tail = ""
    if parts[-1].isdigit():
        tail = f" ({int(parts.pop())} bars)"
    text = SPECIAL.get("_".join(parts)) or " ".join(filter(None, (WORDS.get(p, p) for p in parts)))
    return text[:1].upper() + text[1:] + tail


def _range_label(lo: float, hi: float) -> str:
    if lo <= 0:
        return f"in its lowest {hi:.0%}"
    if hi >= 1:
        return f"in its highest {1 - lo:.0%}"
    return f"between its {lo:.0%} and {hi:.0%} levels"


def term_label(t: dict) -> str:
    if "state" in t:
        return f"{t['model']['kind']} market state {t['state'] + 1} of {t['model']['k']}"
    return f"{feature_label(t['f'])} {_range_label(t['lo'], t['hi'])}"


def title(spec: dict) -> str:
    side = "long" if spec["direction"] > 0 else "short"
    return f"{' and '.join(term_label(t) for t in spec['terms'])}: {side} for {spec['horizon'] * BAR_MINUTES} minutes"


def signature(symbol: str, spec: dict) -> str:
    terms = sorted(json.dumps(t, sort_keys=True) for t in spec["terms"])
    return hashlib.sha1(json.dumps([symbol, terms, spec["direction"], spec["horizon"]]).encode()).hexdigest()


def modules_used(spec: dict) -> list[str]:
    out = []
    for t in spec["terms"]:
        out += [module_of(f) for f in t["model"]["features"]] if "state" in t else [module_of(t["f"])]
    return sorted(set(out))


def freeze(spec: dict, train: pd.DataFrame) -> dict:
    """Turn quantile ranges into fixed numbers using `train` only."""
    terms = []
    for t in spec["terms"]:
        if "state" in t:
            terms.append(dict(t))
            continue
        x = train[t["f"]].to_numpy()
        x = x[~np.isnan(x)]
        if not len(x):
            raise ValueError(f"No data for {t['f']} in the training period")
        terms.append({**t, "above": None if t["lo"] <= 0 else float(np.quantile(x, t["lo"])),
                      "upto": None if t["hi"] >= 1 else float(np.quantile(x, t["hi"]))})
    return {**spec, "terms": terms}


def term_mask(t: dict, feats: pd.DataFrame) -> np.ndarray:
    if "state" in t:
        return predict_states(t["model"], feats) == t["state"]
    if t["f"] not in feats:
        return np.zeros(len(feats), bool)
    x = feats[t["f"]].to_numpy()
    m = ~np.isnan(x)
    if t["above"] is not None:
        m &= x > t["above"]
    if t["upto"] is not None:
        m &= x <= t["upto"]
    return m


def mask(rule: dict, feats: pd.DataFrame) -> np.ndarray:
    m = np.ones(len(feats), bool)
    for t in rule["terms"]:
        m &= term_mask(t, feats)
    return m


def forward_returns(fut: pd.DataFrame, horizon: int, delay: int = 1) -> np.ndarray:
    """Return from the open `delay` bars after the signal bar, held `horizon` bars.

    NaN unless entry and exit are both in the signal's own session with no missing bars, so
    nothing is ever held overnight or across a futures roll.
    """
    n, k = len(fut), delay + horizon
    out = np.full(n, np.nan)
    if n <= k:
        return out
    ts, op = fut.index.to_numpy(), fut.open.to_numpy()
    contiguous = (ts[k:] - ts[:-k]) == np.timedelta64(int(BAR.total_seconds()) * k, "s")
    out[:-k] = np.where(contiguous, np.log(op[k:] / op[delay:n - horizon]), np.nan)
    return out


def take_trades(signal: np.ndarray, fwd: np.ndarray, horizon: int, delay: int = 1) -> np.ndarray:
    """Positions of the trades actually taken: one at a time, next signal only once flat."""
    idx = np.flatnonzero(signal & ~np.isnan(fwd))
    out, free = [], -1
    for i in idx:
        if i >= free:
            out.append(i)
            free = i + delay + horizon
    return np.array(out, dtype=int)

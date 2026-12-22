"""Hypothesis families: which candidates are really the same discovery said differently.

Two candidates are linked when they trade in the same direction and, on the DISCOVERY period
only (so the grouping cannot be steered by validation results), any of these holds:
  * their conditions mostly coincide (same characteristics over overlapping ranges);
  * at least half of the smaller one's trades are entered on the same bars as the other's;
  * their daily results are strongly correlated.
Candidates are taken strongest first (by discovery evidence, before validation is looked at).
Each joins the family of the first lead it is directly similar to, or starts a new family and
leads it. Joining requires similarity to the lead itself, so families cannot chain A-B-C into
one group whose ends have nothing in common. Only leads are tested for
significance on fresh data, so ten variations of one idea count as one test, not ten.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LINK_CONDITIONS = .50
LINK_OVERLAP = .50
LINK_CORR = .60


def _terms(spec):
    out = []
    for t in spec["terms"]:
        out.append(("state", t["model"]["kind"], t["state"], 0) if "state" in t else ("f", t["f"], t["lo"], t["hi"]))
    return out


def condition_similarity(a: dict, b: dict) -> float:
    """Share of conditions in common: same characteristic, ranges overlapping by half or more."""
    ta, tb = _terms(a), _terms(b)
    used, match = set(), 0
    for x in ta:
        for j, y in enumerate(tb):
            if j in used or x[0] != y[0] or x[1] != y[1]:
                continue
            if x[0] == "state":
                ok = x[2] == y[2]
            else:
                inter = min(x[3], y[3]) - max(x[2], y[2])
                ok = inter >= .5 * min(x[3] - x[2], y[3] - y[2])
            if ok:
                used.add(j)
                match += 1
                break
    return match / (len(ta) + len(tb) - match) if ta or tb else 0.0


def features_of(spec) -> set:
    return {f for t in spec["terms"] for f in (t["model"]["features"] if "state" in t else [t["f"]])}


def linker(specs: list[dict], trades: list):
    """link(i, j) -> (similar, measurements), on the trades given (discovery only)."""
    daily = []
    for t in trades:
        s = pd.Series(t.gross, index=pd.DatetimeIndex(t.ts).normalize()).groupby(level=0).sum() if len(t.ts) else pd.Series(dtype=float)
        daily.append(s)
    sets = [set(t.ts.tolist()) for t in trades]

    def daily_corr(i, j):
        """Correlation of daily results over days on which at least one of the two traded. Counting
        days on which neither traded as matching zeros would make unrelated candidates look alike."""
        both = pd.concat([daily[i], daily[j]], axis=1, sort=True).fillna(0.0)
        if len(both) < 3 or (both.std() == 0).any():
            return 0.0
        return float(np.corrcoef(both.iloc[:, 0], both.iloc[:, 1])[0, 1])

    def link(i, j):
        cond = condition_similarity(specs[i], specs[j])
        small = min(len(sets[i]), len(sets[j]))
        overlap = len(sets[i] & sets[j]) / small if small else 0.0
        c = daily_corr(i, j)
        ok = specs[i]["direction"] == specs[j]["direction"] and (cond >= LINK_CONDITIONS or overlap >= LINK_OVERLAP or c >= LINK_CORR)
        return ok, {"a": i, "b": j, "conditions": cond, "overlap": overlap, "correlation": c}

    return link


def families(specs: list[dict], trades: list, leads_by: list[float]) -> dict:
    """`trades[i]` has `.ts` (entry times) and `.gross` for candidate i on the discovery period."""
    n = len(specs)
    link = linker(specs, trades)
    groups: dict[int, list[int]] = {}
    pairs = []
    for i in sorted(range(n), key=lambda i: -leads_by[i]):
        for lead in groups:
            ok, p = link(lead, i)
            if ok:
                groups[lead].append(i)
                pairs.append(p)
                break
        else:
            groups[i] = [i]
    fams, member = [], {}
    for k, (lead, idx) in enumerate(groups.items()):
        inner = [p for p in pairs if p["a"] == lead and p["b"] in idx]
        shared = set.intersection(*[features_of(specs[i]) for i in idx]) if len(idx) > 1 else set()
        fam = {"family": k + 1, "lead": lead, "members": sorted(idx), "size": len(idx), "shared": sorted(shared),
               "max_overlap": max((p["overlap"] for p in inner), default=None),
               "max_correlation": max((p["correlation"] for p in inner), default=None),
               "max_conditions": max((p["conditions"] for p in inner), default=None)}
        fams.append(fam)
        for i in idx:
            member[i] = fam
    return {"families": fams, "member": member, "links": pairs}

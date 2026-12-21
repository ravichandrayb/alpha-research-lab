"""Scores every proposed condition on the discovery period and keeps an honest count of attempts."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..strategy.rules import freeze, term_mask
from ..validation.stats import benjamini_hochberg


def _key(t):
    return (t["model"]["kind"], t["state"]) if "state" in t else (t["f"], t["lo"], t["hi"])


def score_all(proposals: list[tuple[str, list]], feats: pd.DataFrame, fwd: dict, cost: np.ndarray, cfg, progress=None) -> pd.DataFrame:
    """One row per condition, direction and horizon, with net t-statistic (days as clusters)."""
    day = pd.factorize(feats.index.normalize())[0]
    nd = day.max() + 1
    cache: dict = {}
    # The mean cost is subtracted per trade; charges vary by well under 0.1 bps between bars.
    c = float(np.nanmean(cost))
    ret = {h: np.nan_to_num(fwd[h] * 1e4) for h in cfg.horizons}
    valid = {h: ~np.isnan(fwd[h]) for h in cfg.horizons}
    rows = []
    for i, (engine, terms) in enumerate(proposals):
        m = None
        for t in terms:
            k = _key(t)
            if k not in cache:
                cache[k] = term_mask(freeze({"terms": [t]}, feats)["terms"][0], feats)
            m = cache[k] if m is None else m & cache[k]
        for h in cfg.horizons:
            sel = np.flatnonzero(m & valid[h])
            if len(sel) < cfg.min_rows:
                continue
            d = day[sel]
            s, n = np.bincount(d, ret[h][sel], nd), np.bincount(d, minlength=nd)
            days = int((n > 0).sum())
            if days < cfg.min_days:
                continue
            tot = n.sum()
            mean = s.sum() / tot
            se = np.sqrt(((s - mean * n) ** 2).sum() * days / (days - 1)) / tot
            if se <= 0:
                continue
            for direction in (1, -1):
                rows.append((i, engine, direction, h, tot, days, direction * mean, (direction * mean - c) / se, direction * mean / se))
        if progress and i % 500 == 0:
            progress(i / len(proposals))
    df = pd.DataFrame(rows, columns=["proposal", "engine", "direction", "horizon", "rows", "days", "gross_bps", "t_net", "t_gross"])
    df["p_net"] = norm.sf(df.t_net)
    # Two separate questions. Here: is the relationship real, given how many were tried (before costs)?
    # Whether it also pays after costs is judged later, on data this search never saw.
    df["p_gross"] = norm.sf(df.t_gross)
    df["q_gross"] = benjamini_hochberg(df.p_gross.to_numpy()) if len(df) else []
    return df


def shortlist(scores: pd.DataFrame, proposals, feats, cfg, keep: set[int]) -> pd.DataFrame:
    """Best candidates first, skipping any that fire on mostly the same bars as a better one."""
    picked, masks = [], []
    for row in scores.sort_values("t_net", ascending=False).itertuples():
        if len(picked) >= cfg.shortlist or row.t_net < 0:
            break
        if row.proposal in keep:
            continue
        rule = freeze({"terms": proposals[row.proposal][1]}, feats)
        m = np.ones(len(feats), bool)
        for t in rule["terms"]:
            m &= term_mask(t, feats)
        if any(d == row.direction and (m & o).sum() > cfg.max_overlap * min(m.sum(), o.sum()) for o, d in masks):
            continue
        picked.append(row.Index)
        masks.append((m, row.direction))
    # User-written questions always go through, in their better direction, whatever they scored.
    for i in keep:
        mine = scores[scores.proposal == i]
        if len(mine):
            picked.append(mine.t_net.idxmax())
    return scores.loc[list(dict.fromkeys(picked))]

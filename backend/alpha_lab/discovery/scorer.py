"""Scores every proposed condition on the discovery period and keeps an honest count of attempts."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..strategy.rules import freeze, term_mask
from ..validation.stats import benjamini_hochberg, daily_t


def _key(t):
    return (t["model"]["kind"], t["state"]) if "state" in t else (t["f"], t["lo"], t["hi"])


def score_all(proposals: list[tuple[str, list]], feats: pd.DataFrame, fwd: dict, cost: np.ndarray, cfg, progress=None) -> pd.DataFrame:
    """One row per condition, direction and horizon, with net t-statistic (days as clusters)."""
    day = pd.factorize(feats.index.normalize())[0]
    nd = day.max() + 1
    cache: dict = {}
    # Mean cost per holding period: the exit spread depends on when a trade leaves.
    c = {h: float(np.nanmean(cost[h])) for h in cfg.horizons} if isinstance(cost, dict) else {h: float(np.nanmean(cost)) for h in cfg.horizons}
    ret = {h: np.nan_to_num(fwd[h] * 1e4) for h in cfg.horizons}
    valid = {h: ~np.isnan(fwd[h]) for h in cfg.horizons}
    # Simply holding: every conditional result is compared with this, so drift is not mistaken for discovery.
    base = {h: float(ret[h][valid[h]].mean()) if valid[h].any() else 0.0 for h in cfg.horizons}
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
                rows.append((i, engine, direction, h, tot, days, direction * mean, (direction * mean - c[h]) / se, direction * mean / se,
                             direction * (mean - base[h]) / se))
        if progress and i % 500 == 0:
            progress(i / len(proposals))
    df = pd.DataFrame(rows, columns=["proposal", "engine", "direction", "horizon", "rows", "days", "gross_bps", "t_net", "t_gross", "t_excess"])
    df["p_net"] = norm.sf(df.t_net)
    # Two separate questions. Here: is the relationship real, given how many were tried (before costs)?
    # Whether it also pays after costs is judged later, on data this search never saw.
    df["p_gross"] = norm.sf(df.t_gross)
    df["q_gross"] = benjamini_hochberg(df.p_gross.to_numpy()) if len(df) else []
    df["p_excess"] = norm.sf(df.t_excess)
    df["q_excess"] = benjamini_hochberg(df.p_excess.to_numpy()) if len(df) else []
    return df


def shortlist(scores: pd.DataFrame, proposals, feats, cfg, keep: set[int]) -> pd.DataFrame:
    """Best candidates first, skipping any that fire on mostly the same bars as a better one.

    Ranking everything on one list lets whichever direction and holding period clears a fixed cost
    most easily (in a rising market: long, longest hold) fill every place. So each direction and
    holding period first gets an equal share of the places for its own best candidates, and only
    then are the rest filled from the overall ranking. Candidates that lose after costs even on
    the data they were found in are never sent on.
    """
    from ..validation.similarity import LINK_CONDITIONS, condition_similarity
    picked, masks, specs = [], [], []

    def take(row):
        if row.proposal in keep or row.Index in picked:
            return False
        rule = freeze({"terms": proposals[row.proposal][1]}, feats)
        m = np.ones(len(feats), bool)
        for t in rule["terms"]:
            m &= term_mask(t, feats)
        if any(d == row.direction and (m & o).sum() > cfg.max_overlap * min(m.sum(), o.sum()) for o, d in masks):
            return False
        # Family-level diversity: at most `family_cap` candidates that resemble one another (same
        # direction, mostly the same conditions or bars), so the places go to different ideas.
        spec = {"terms": proposals[row.proposal][1], "direction": row.direction}
        alike = sum(1 for (o, d), s in zip(masks, specs) if d == row.direction and (
            condition_similarity(spec, s) >= LINK_CONDITIONS or (m & o).sum() > .5 * max(min(m.sum(), o.sum()), 1)))
        if alike >= cfg.family_cap:
            return False
        picked.append(row.Index)
        masks.append((m, row.direction))
        specs.append(spec)
        return True

    ranked = scores[scores.t_net > 0].sort_values("t_net", ascending=False)
    cells = ranked.groupby(["direction", "horizon"]) if cfg.balance_shortlist else []
    share = cfg.shortlist // max(len(scores.groupby(["direction", "horizon"])), 1) if cfg.balance_shortlist else 0
    for _, cell in cells:
        n = 0
        for row in cell.itertuples():
            if n >= share:
                break
            n += take(row)
    for row in ranked.itertuples():
        if len(picked) >= cfg.shortlist:
            break
        take(row)
    # User-written questions always go through, in their better direction, whatever they scored.
    for i in keep:
        mine = scores[scores.proposal == i]
        if len(mine):
            picked.append(mine.t_net.idxmax())
    return scores.loc[list(dict.fromkeys(picked))]


def coverage(scores: pd.DataFrame, chosen: pd.DataFrame, feats: pd.DataFrame, fwd: dict, cost) -> list[dict]:
    """For every direction and holding period: how much was searched, how good the best was, and
    how much simply holding would have made (the drift every conditional result competes with)."""
    day = feats.index.normalize().to_numpy()
    out = []
    for (d, h), g in scores.groupby(["direction", "horizon"]):
        ok = ~np.isnan(fwd[h])
        base, base_t, _ = daily_t(d * fwd[h][ok] * 1e4, day[ok])
        out.append({"direction": "long" if d > 0 else "short", "horizon": int(h), "minutes": int(h) * 5, "tested": int(len(g)),
                    "baseline_bps": base, "baseline_t": base_t, "cost_bps": float(np.nanmean(cost[h])) if isinstance(cost, dict) else cost,
                    "best_gross_bps": float(g.gross_bps.max()), "best_t_gross": float(g.t_gross.max()),
                    "median_t_gross": float(g.t_gross.median()), "beat_zero": int((g.q_gross <= .10).sum()),
                    "real_before_costs": int((g.q_excess <= .10).sum()),
                    "clear_costs": int((g.t_net > 1.645).sum()), "best_t_net": float(g.t_net.max()),
                    "shortlisted": int(((chosen.direction == d) & (chosen.horizon == h)).sum())})
    return out

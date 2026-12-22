"""Four independent ways of proposing hypotheses. None of them decides whether one is any good.

Every engine sees the discovery period only and hands back rule specs. The scorer then
tests each one, and every single test is counted for the multiple-testing correction.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import chi2

from ..features.engine import MODULES, module_of
from ..strategy.rules import feature_label
from .states import fit_states, predict_states

QUINTILES = [(i / 5, (i + 1) / 5) for i in range(5)]
OUTER_THIRDS = [(0.0, .33), (.67, 1.0)]


def q(f, lo, hi):
    return {"f": f, "lo": round(float(lo), 2), "hi": round(float(hi), 2)}


def rank_features(feats: pd.DataFrame, target: np.ndarray, k: int, seed: int) -> list[tuple[str, float]]:
    """Top features by mutual information with forward return OR its size, skipping near-copies."""
    from sklearn.feature_selection import mutual_info_regression
    ok = np.flatnonzero(~np.isnan(target))
    rng = np.random.default_rng(seed)
    ok = np.sort(rng.choice(ok, min(6000, len(ok)), replace=False))
    x = feats.iloc[ok]
    x = x.loc[:, x.notna().mean() > .4]
    ranked = x.rank(pct=True).fillna(.5)
    y = pd.Series(target[ok]).rank(pct=True).to_numpy()
    mi = pd.Series(mutual_info_regression(ranked, y, random_state=seed, n_neighbors=5), index=x.columns).sort_values(ascending=False)
    corr = ranked.corr().abs()
    chosen: list[str] = []
    for f in mi.index:
        if all(corr.loc[f, g] < .85 for g in chosen):
            chosen.append(f)
        if len(chosen) == k:
            break
    return [(f, float(mi[f])) for f in chosen]


def statistical(feats, fwd, cfg, log):
    """Conditional means: every feature in five bins, then pairs of the most informative features."""
    specs = [[q(f, *b)] for f in feats.columns for b in QUINTILES]
    top = rank_features(feats, fwd[cfg.horizons[len(cfg.horizons) // 2]], cfg.pair_features, cfg.seed)
    # Keep every research module in the running, not only whichever scores highest today.
    names = [f for f, _ in top]
    for a, b in combinations(names, 2):
        specs += [[q(a, *x), q(b, *y)] for x in OUTER_THIRDS for y in OUTER_THIRDS]
    log("statistical", "Most informative characteristics", "Mutual information with the forward return, near-copies removed.",
        {"features": [{"name": feature_label(f), "module": MODULES[module_of(f)], "score": s} for f, s in top[:12]]})
    return specs


def refinement(feats, fwd, cfg, log):
    """Stepwise search: keep the strongest conditions and see what sharpens them, one term at a time.

    Reaches three-way effects that a full grid could not afford. It is also the greediest engine,
    so every step it tries is returned and counted, not only the winners.
    """
    from .scorer import score_all
    cost = np.zeros(len(feats))
    names = [f for f in feats if feats[f].notna().mean() > .4]
    first = [(0, .2), (.8, 1), (0, .4), (.6, 1)]
    then = [(0, .4), (0, .5), (.5, 1), (.6, 1)]
    level = [[q(f, *b)] for f in names for b in first]
    everything, story = list(level), []
    for depth in (2, 3):
        got = score_all([("refinement", t) for t in level], feats, fwd, cost, cfg).sort_values("t_gross", ascending=False)
        beam, used = [], {}
        for row in got.itertuples():
            terms = level[row.proposal]
            key = tuple(sorted(t["f"] for t in terms))
            # At most three starting points per leading characteristic, one per combination.
            if key in beam_keys(beam) or used.get(terms[0]["f"], 0) >= 3:
                continue
            used[terms[0]["f"]] = used.get(terms[0]["f"], 0) + 1
            beam.append(terms)
            if len(beam) == cfg.beam:
                break
        level = [t + [q(f, *b)] for t in beam for f in names if f not in {x["f"] for x in t} for b in then]
        everything += level
        story.append({"step": depth, "kept": len(beam), "tried": len(level)})
    log("refinement", "Stepwise refinement", "How many combinations were tried at each step. All of them count towards the correction for luck.",
        {"steps": story})
    return everything


def beam_keys(beam):
    return {tuple(sorted(t["f"] for t in terms)) for terms in beam}


REGIME_VOL = {"Calm": (0.0, .33), "Normal": (.33, .67), "Volatile": (.67, 1.0)}
REGIME_TREND = {"falling": (0.0, .5), "rising": (.5, 1.0)}


def regimes(feats, fwd, cfg, log):
    """Conditional research: the most informative conditions, tested inside each market regime.

    An effect that exists only in volatile, falling markets is invisible on average and easy to
    miss. Regimes are built from past-only characteristics: the week's realised volatility
    (three bands) and the last five sessions' trend (two halves).
    """
    if "vol_level" not in feats or "price_trend_375" not in feats:
        return []
    day = feats.index.normalize().to_numpy()
    from ..validation.stats import daily_t
    from ..strategy.rules import freeze, mask
    table, specs = [], []
    top = [f for f, _ in rank_features(feats, fwd[cfg.horizons[len(cfg.horizons) // 2]], cfg.regime_features, cfg.seed)
           if f not in ("vol_level", "price_trend_375")]
    for vname, vr in REGIME_VOL.items():
        for tname, tr in REGIME_TREND.items():
            base = [q("vol_level", *vr), q("price_trend_375", *tr)]
            m = mask(freeze({"terms": base}, feats), feats)
            row = {"regime": f"{vname}, {tname}", "share": float(m.mean())}
            for h in cfg.horizons:
                ok = m & ~np.isnan(fwd[h])
                mean, t, _ = daily_t(fwd[h][ok] * 1e4, day[ok])
                row[f"long_{h * 5}m"], row[f"t_{h * 5}m"] = mean, t
            table.append(row)
            specs += [base + [q(f, *b)] for f in top for b in ((0, .2), (.8, 1), (0, .33), (.67, 1))]
    log("regimes", "Drift in each market regime", "Average move from simply holding long, before costs, in each regime of the discovery period. "
        "Conditional effects inside each regime are compared with this, not with zero.", {"regimes": table, "horizons": [h * 5 for h in cfg.horizons]})
    return specs


def clustering(feats, fwd, cfg, log):
    specs, mid = [], cfg.horizons[len(cfg.horizons) // 2]
    top = [f for f, _ in rank_features(feats, fwd[mid], 10, cfg.seed)]
    for kind, k in (("K-means", 5), ("Gaussian mixture", 4), ("Hidden Markov", 3)):
        model = fit_states(kind, k, feats, cfg.seed)
        if model is None:
            continue
        states = predict_states(model, feats)
        table = []
        for s in range(k):
            m = states == s
            if m.sum() < cfg.min_rows:
                continue
            term = {"model": model, "state": s}
            specs.append([term])
            specs += [[term, q(f, *b)] for f in top for b in OUTER_THIRDS]
            r = fwd[mid][m]
            stay = (states[1:][m[:-1]] == s).mean()
            avg = feats.loc[m, model["features"]].mean()
            z = ((avg - np.array(model["center"])) / np.array(model["scale"])).sort_values(key=abs, ascending=False)
            table.append({"state": s + 1, "share": float(m.mean()), "bars_in_a_row": float(1 / max(1 - stay, 1e-3)),
                          "mean_bps": float(np.nanmean(r) * 1e4), "volatility_bps": float(np.nanstd(r) * 1e4),
                          "looks_like": [f"{feature_label(f)} {'high' if v > 0 else 'low'}" for f, v in z.head(3).items()]})
        log("clustering", f"{kind}: {k} recurring market states",
            f"Average outcome over the next {mid * 5} minutes in each state, before costs.", {"states": table})
    return specs


def _paths(nodes, root):
    """All root-to-leaf paths as {(feature, side): threshold}."""
    stack = [(root, {})]
    while stack:
        i, path = stack.pop()
        f, thr, left, right = nodes(i)
        if f is None:
            yield path
            continue
        lo, hi = path.get(f, (-np.inf, np.inf))
        stack.append((left, {**path, f: (lo, min(hi, thr))}))
        stack.append((right, {**path, f: (max(lo, thr), hi)}))


def nonlinear(feats, fwd, cfg, log):
    """Shallow random forests and XGBoost, mined for readable rules instead of used as black boxes."""
    from sklearn.ensemble import RandomForestRegressor
    from xgboost import XGBRegressor
    x = feats.loc[:, feats.notna().mean() > .4].rank(pct=True).fillna(.5).astype("float32")
    names = list(x.columns)
    specs, seen, together, gain = [], set(), {}, pd.Series(0.0, index=names)
    for h in cfg.horizons:
        ok = ~np.isnan(fwd[h])
        y = fwd[h][ok]
        y = np.clip(y / y.std(), -4, 4)
        X = x.to_numpy()[ok]
        leaf = max(cfg.min_rows, int(.01 * len(y)))
        rf = RandomForestRegressor(60, max_depth=3, min_samples_leaf=leaf, max_features=.2, max_samples=.6,
                                   n_jobs=-1, random_state=cfg.seed).fit(X, y)
        xgb = XGBRegressor(n_estimators=60, max_depth=3, learning_rate=.1, subsample=.6, colsample_bytree=.2,
                           min_child_weight=leaf, n_jobs=2, random_state=cfg.seed).fit(X, y)
        gain += rf.feature_importances_ + xgb.feature_importances_
        readers = []
        for est in rf.estimators_:
            t = est.tree_
            readers.append((lambda i, t=t: (None if t.children_left[i] < 0 else t.feature[i], t.threshold[i],
                                            t.children_left[i], t.children_right[i]), 0))
        frame = xgb.get_booster().trees_to_dataframe()
        for _, g in frame.groupby("Tree"):
            d = g.set_index("ID")[["Feature", "Split", "Yes", "No"]].to_dict("index")
            readers.append((lambda i, d=d: (None if d[i]["Feature"] == "Leaf" else int(d[i]["Feature"][1:]), d[i]["Split"],
                                            d[i]["Yes"], d[i]["No"]), g.ID.iloc[0]))
        for nodes, root in readers:
            for path in _paths(nodes, root):
                terms = []
                for f, (lo, hi) in path.items():
                    # Round to the nearest 5% so a rule cannot lean on one lucky cut-off.
                    lo, hi = max(0, round(lo * 20) / 20) if np.isfinite(lo) else 0, min(1, round(hi * 20) / 20) if np.isfinite(hi) else 1
                    if hi - lo < .1:
                        terms = None
                        break
                    if (lo, hi) != (0, 1):
                        terms.append(q(names[f], lo, hi))
                if not terms:
                    continue
                for a, b in combinations(sorted(t["f"] for t in terms), 2):
                    together[(a, b)] = together.get((a, b), 0) + 1
                key = tuple(sorted((t["f"], t["lo"], t["hi"]) for t in terms))
                if key not in seen:
                    seen.add(key)
                    specs.append(terms)
    pairs = sorted(together.items(), key=lambda kv: -kv[1])[:10]
    log("nonlinear", "Characteristics that trees combine most often",
        "Pairs that appear together in random-forest and XGBoost rules.",
        {"pairs": [{"a": feature_label(a), "b": feature_label(b), "count": n} for (a, b), n in pairs]})
    return specs


def timeseries(feats, fwd, cfg, log, r=None, peer_r=None):
    """Autocorrelation, volatility clustering, lead-lag and regime shifts: first described, then traded."""
    ok = ~np.isnan(r)
    x = r[ok]
    n = len(x)
    if n > 500:
        def acf(v, k):
            v = v - v.mean()
            return float((v[k:] * v[:-k]).sum() / (v * v).sum())
        rho = [acf(x, k) for k in range(1, 7)]
        lb = n * (n + 2) * sum(a * a / (n - k) for k, a in enumerate(rho, 1))
        rho2 = [acf(x ** 2, k) for k in range(1, 7)]
        arch = n * sum(a * a for a in rho2)
        log("timeseries", "Return autocorrelation" + (" present" if chi2.sf(lb, 6) < .01 else " not detected"),
            "Ljung-Box test on 5-minute returns. Volatility clustering inflates this test, so treat it as a hint.",
            {"lags": [{"lag": k, "value": a} for k, a in enumerate(rho, 1)], "p": float(chi2.sf(lb, 6)), "band": 1.96 / np.sqrt(n)})
        log("timeseries", "Volatility clustering" + (" present" if chi2.sf(arch, 6) < .01 else " not detected"),
            "Autocorrelation of squared 5-minute returns (ARCH-type test).",
            {"lags": [{"lag": k, "value": a} for k, a in enumerate(rho2, 1)], "p": float(chi2.sf(arch, 6)), "band": 1.96 / np.sqrt(n)})
    if peer_r is not None:
        both = ~np.isnan(r) & ~np.isnan(peer_r)
        a, b = r[both], peer_r[both]
        if len(a) > 500:
            cc = []
            for k in range(-3, 4):
                u, w = (a[k:], b[:len(b) - k]) if k > 0 else (a[:len(a) + k], b[-k:]) if k < 0 else (a, b)
                cc.append({"lag": k, "value": float(np.corrcoef(u, w)[0, 1])})
            lead = max((c for c in cc if c["lag"] != 0), key=lambda c: abs(c["value"]))
            strong = abs(lead["value"]) > 4 / np.sqrt(len(a))
            who = "The related index leads" if lead["lag"] > 0 else "This index leads the related one"
            log("timeseries", f"{who} by {abs(lead['lag']) * 5} minutes" if strong else "No lead-lag between the two indices",
                "Correlation at different lags. A positive lag means the related index moved first.",
                {"lags": cc, "band": 1.96 / np.sqrt(len(a))})
    cusum = feats.get("vol_cusum")
    if cusum is not None:
        hot = (cusum > cusum.quantile(.95)).to_numpy()
        starts = np.flatnonzero(hot[1:] & ~hot[:-1]) + 1
        log("timeseries", f"{len(starts)} upward shifts in volatility",
            "Moments when squared returns ran well above their weekly norm.",
            {"recent": [str(feats.index[i]) for i in starts[-8:]]})
    specs = []
    regimes = [f for f in ("vol_day_vs_week", "vol_cusum", "vol_autocorr", "vol_variance_ratio", "vol_rank", "rel_corr") if f in feats]
    triggers = [f for f in feats if f.startswith(("price_ret_", "rel_gap_", "rel_peer_ret_", "price_vs_vwap"))]
    for g in regimes:
        for t in triggers:
            specs += [[q(g, *a), q(t, *b)] for a in OUTER_THIRDS for b in ((0, .2), (.8, 1))]
    return specs

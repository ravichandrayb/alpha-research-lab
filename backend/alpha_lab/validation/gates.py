"""The gauntlet. A candidate must pass every gate, in order, before paper trading.

The holdout is the last gate and is only opened for candidates that passed all the others.
Each look at it is recorded for good and makes the bar higher for every later look.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import ResearchConfig
from ..strategy.rules import forward_returns, freeze, mask, modules_used, take_trades
from .splits import Split, check_disjoint, purged_kfold, rows, walk_forward
from . import similarity
from .stats import benjamini_hochberg, bootstrap_mean, daily_t, summary

GATES = [
    ("lookahead", "No look-ahead"), ("leakage", "No leakage between training and testing"),
    ("discovery_fdr", "Survives the count of everything tried"), ("purged_cv", "Purged cross-validation"),
    ("sample", "Enough trades"), ("walk_forward", "Walk-forward"), ("validation_fdr", "Significant on fresh data"),
    ("costs", "Survives higher costs"), ("delay", "Survives a late entry"), ("regimes", "Stable across market regimes"),
    ("months", "Not one lucky month"), ("holdout", "Final holdout"),
]
LABEL = dict(GATES)


@dataclass
class Trades:
    ts: np.ndarray = field(default_factory=lambda: np.array([], "datetime64[ns]"))
    gross: np.ndarray = field(default_factory=lambda: np.array([]))
    cost: np.ndarray = field(default_factory=lambda: np.array([]))
    slip: np.ndarray = field(default_factory=lambda: np.array([]))      # the spread-and-impact part of cost

    @property
    def net(self):
        return self.gross - self.cost

    @property
    def day(self):
        return self.ts.astype("datetime64[D]")

    @staticmethod
    def join(parts):
        parts = [p for p in parts if len(p.ts)]
        if not parts:
            return Trades()
        fill = lambda p: p.slip if len(p.slip) == len(p.ts) else np.zeros(len(p.ts))
        t = Trades(*(np.concatenate([getattr(p, a) for p in parts]) for a in ("ts", "gross", "cost")), np.concatenate([fill(p) for p in parts]))
        o = np.argsort(t.ts)
        return Trades(t.ts[o], t.gross[o], t.cost[o], t.slip[o])


class Evaluator:
    def __init__(self, fut: pd.DataFrame, feats: pd.DataFrame, cost_model, split: Split, cfg: ResearchConfig, audit: dict):
        self.fut, self.feats, self.model, self.split, self.cfg, self.audit = fut, feats, cost_model, split, cfg, audit
        self.fwd: dict = {}
        self._costs: dict = {}
        self.calendar = np.unique(fut.index.normalize().to_numpy())
        disc = feats[rows(feats.index, split.discovery)]
        self.vol_cuts = disc["vol_level"].quantile([1 / 3, 2 / 3]).to_numpy() if "vol_level" in feats else None

    def _fwd(self, h, delay=1):
        if (h, delay) not in self.fwd:
            self.fwd[h, delay] = forward_returns(self.fut, h, delay) * 1e4
        return self.fwd[h, delay]

    def cost(self, h, delay=1):
        if (h, delay) not in self._costs:
            self._costs[h, delay] = self.model.round_trip(self.fut, self.feats, h, delay)
        return self._costs[h, delay]

    def trades(self, rule: dict, sessions: np.ndarray, delay: int = 1) -> Trades:
        r = rows(self.feats.index, sessions)
        sub = self.feats[r]
        fwd = self._fwd(rule["horizon"], delay)[r]
        i = take_trades(mask(rule, sub), fwd, rule["horizon"], delay)
        total, slip = self.cost(rule["horizon"], delay)
        return Trades(sub.index.to_numpy()[i].astype("datetime64[ns]"), rule["direction"] * fwd[i], total[r][i], slip[r][i])

    def _learn(self, spec, sessions):
        return freeze(spec, self.feats[rows(self.feats.index, sessions)])

    def regime(self, ts: np.ndarray) -> np.ndarray:
        f = self.feats.loc[pd.DatetimeIndex(ts)]
        if self.vol_cuts is None:
            return np.full(len(ts), "All")
        v = np.array(["Calm", "Normal", "Volatile"])[np.searchsorted(self.vol_cuts, f["vol_level"].to_numpy()).clip(0, 2)]
        up = np.where(f["price_trend_375"].to_numpy() >= 0, "rising", "falling")
        return np.char.add(np.char.add(v, ", "), up)

    # -- everything that needs one candidate only
    def examine(self, spec: dict, disc: dict) -> dict:
        cfg, g, ev = self.cfg, {}, {}
        used = {f for t in spec["terms"] for f in (t["model"]["features"] if "state" in t else [t["f"]])}
        bad = sorted(used & set(self.audit["leaking"]))
        g["lookahead"] = _gate(not bad, len(bad), 0, f"Inputs rebuilt with later data deleted at {self.audit['moments_checked']} random moments; "
                               + (f"these changed: {', '.join(bad)}." if bad else "none changed."))

        folds, parts, clean = [], [], True
        for tr, te in purged_kfold(self.split.discovery, cfg.cv_folds, cfg.embargo_sessions):
            clean &= check_disjoint(tr, te, cfg.embargo_sessions, self.calendar)
            t = self.trades(self._learn(spec, tr), te)
            folds.append(_fold(te, t))
        ev["cv_folds"] = folds
        wins = np.mean([(f["net"] or 0) > 0 for f in folds])
        g["purged_cv"] = _gate(wins >= cfg.min_fold_win, wins, cfg.min_fold_win,
                               f"Profitable after costs in {sum((f['net'] or 0) > 0 for f in folds)} of {len(folds)} held-out blocks.")

        wf, wf_rules = [], []
        for tr, te in walk_forward(self.split.discovery, self.split.validation, cfg.wf_folds, cfg.embargo_sessions):
            clean &= check_disjoint(tr, te, cfg.embargo_sessions, self.calendar)
            rule = self._learn(spec, tr)
            wf_rules.append((rule, te))
            t = self.trades(rule, te)
            parts.append(t)
            wf.append(_fold(te, t))
        ev["wf_folds"] = wf
        g["leakage"] = _gate(clean, None, None, f"Training and test sessions never touch; {cfg.embargo_sessions} session(s) removed between them. "
                             "All trades close the same day." if clean else "A training session overlaps its test block.")
        v = Trades.join(parts)
        s = summary(v.net, v.gross, v.day, len(self.split.validation))
        s["interval"] = bootstrap_mean(v.net, v.day, cfg.bootstrap, cfg.seed)
        s["gross_interval"] = bootstrap_mean(v.gross, v.day, cfg.bootstrap, cfg.seed)
        ev["validation"] = s
        ev["_v"] = v
        r = rows(self.feats.index, self.split.validation)
        fw = self._fwd(spec["horizon"])[r]
        ok = ~np.isnan(fw)
        base, base_t, _ = daily_t(spec["direction"] * fw[ok], self.feats.index.normalize().to_numpy()[r][ok])
        # What simply holding in the same direction for the same time made over the same sessions.
        excess = (s["gross"] - base) if s["gross"] is not None else None
        se_g = abs(s["gross"] / s["gross_t"]) if s["gross"] and s["gross_t"] else None
        ev["baseline"] = {"gross": base, "t": base_t, "excess": excess, "excess_t": excess / se_g if se_g and excess is not None else None}
        g["sample"] = _gate(s["trades"] >= cfg.min_trades, s["trades"], cfg.min_trades, f"{s['trades']} trades over {s['days']} days in validation.")
        won = np.mean([(f["net"] or 0) > 0 for f in wf])
        net = s["net"] or 0.0
        g["walk_forward"] = _gate(net > 0 and won >= cfg.min_fold_win, won, cfg.min_fold_win,
                                  f"{net:+.1f} bps per trade after costs; profitable in {sum((f['net'] or 0) > 0 for f in wf)} of {len(wf)} steps, re-learning cut-offs each time.")

        extra = (cfg.cost_stress - 1) * (float(v.slip.mean()) if len(v.slip) else 2 * cfg.slippage_bps)
        g["costs"] = _gate(net - extra > 0 and s["trades"] > 0, net - extra, 0,
                           f"{net - extra:+.1f} bps per trade with spread and impact {cfg.cost_stress:g} times higher.")
        late = Trades.join([self.trades(r, te, delay=2) for r, te in wf_rules])
        ln = float(late.net.mean()) if len(late.ts) else 0.0
        g["delay"] = _gate(ln > 0, ln, 0, f"{ln:+.1f} bps per trade when entered 5 minutes late.")

        reg = []
        if len(v.ts):
            labels = self.regime(v.ts)
            for name in sorted(set(labels)):
                m = labels == name
                reg.append({"regime": str(name), "trades": int(m.sum()), "net": float(v.net[m].mean())})
        ev["regimes"] = reg
        judged = [r for r in reg if r["trades"] >= cfg.min_regime_trades]
        good = np.mean([r["net"] > 0 for r in judged]) if judged else 0.0
        g["regimes"] = _gate(len(judged) >= 2 and good >= cfg.min_regime_win, good, cfg.min_regime_win,
                             f"Profitable in {sum(r['net'] > 0 for r in judged)} of {len(judged)} regimes with at least {cfg.min_regime_trades} trades."
                             + (" At least two are needed to judge." if len(judged) < 2 else ""))
        months = pd.Series(v.net, index=pd.DatetimeIndex(v.ts)).groupby(lambda t: f"{t:%Y-%m}").sum() if len(v.ts) else pd.Series(dtype=float)
        ev["months"] = [{"month": k, "net": float(x)} for k, x in months.items()]
        share = float(months.max() / months.sum()) if len(months) and months.sum() > 0 else 1.0
        g["months"] = _gate(share <= cfg.max_month_share, share, cfg.max_month_share, f"The best month supplies {share:.0%} of validation profit."
                            if months.sum() > 0 else "No overall profit in validation.")
        ev["_discovery_t"] = disc["t"]
        g["discovery_fdr"] = _gate(disc["q"] <= cfg.discovery_fdr, disc["q"], cfg.discovery_fdr,
                                   f"Compared with simply holding in the same direction, the effect before costs has a false-discovery rate of {_p(disc['q'])} "
                                   f"after counting all {disc['trials']:,} attempts.")
        ev["modules"] = modules_used(spec)
        return {"gates": g, "evidence": ev}

    def finish(self, specs: list[dict], results: list[dict], open_holdout, seen: list | None = None, sigs: list | None = None) -> None:
        """Gates that need the whole batch: the fresh-data correction, then the holdout."""
        cfg = self.cfg
        lead_by = [r["evidence"]["_discovery_t"] for r in results]
        disc_trades = [self.trades(freeze(s, self.feats[rows(self.feats.index, self.split.discovery)]), self.split.discovery) for s in specs]
        fam = similarity.families(specs, disc_trades, lead_by)
        leads = [f["lead"] for f in fam["families"]]
        p = np.array([results[i]["evidence"]["validation"]["p"] for i in leads])
        q = dict(zip(leads, benjamini_hochberg(p))) if leads else {}
        for i, r in enumerate(results):
            f = fam["member"][i]
            r["evidence"]["family"] = {"family": f["family"], "lead": f["lead"] == i, "size": f["size"], "lead_index": f["lead"],
                                       "members_index": f["members"], "shared": f["shared"], "max_overlap": f["max_overlap"],
                                       "max_correlation": f["max_correlation"], "max_conditions": f["max_conditions"]}
            if i in q:
                r["gates"]["validation_fdr"] = _gate(q[i] <= cfg.validation_fdr, float(q[i]), cfg.validation_fdr,
                                                     f"False-discovery rate {_p(q[i])} across the {len(leads)} independent families tested on fresh data.")
            else:
                r["gates"]["validation_fdr"] = _gate(False, None, None, f"A variant in family {f['family']}. Only each family's lead, "
                                                     "chosen on discovery data before validation, is tested, so variations of one idea count once.")
        self.families = fam
        ready = [i for i, r in enumerate(results) if all(x["passed"] for x in r["gates"].values())]
        ready.sort(key=lambda i: results[i]["evidence"]["validation"]["p"])
        # Several survivors are often the same effect in different words. Opening the holdout for each
        # would use up its value, so near-copies wait, and only the strongest few are opened per run.
        through: list[int] = []
        blocked: dict = {}
        for i in ready:
            # Data that has already been used to judge this idea cannot confirm it a second time.
            prior = _already_seen(specs[i], (sigs or [None] * len(specs))[i], seen or [])
            if prior:
                blocked[i] = prior
                continue
            mine = set(results[i]["evidence"]["_v"].ts.tolist())
            near = any(len(mine & set(results[j]["evidence"]["_v"].ts.tolist())) > .4 * min(len(mine), len(results[j]["evidence"]["_v"].ts))
                       for j in through)
            if not near and len(through) < cfg.holdout_opens:
                through.append(i)
        looks = open_holdout(through) if through else 0
        for i, (spec, r) in enumerate(zip(specs, results)):
            ev = r["evidence"]
            ev.pop("_discovery_t", None)
            v = ev.pop("_v")
            ev["equity"] = _equity(v, "validation")
            ev["trade_times"] = [str(t)[:16] for t in pd.DatetimeIndex(v.ts)]
            if i in blocked:
                p = blocked[i]
                ev["holdout_reused"] = p
                r["gates"]["holdout"] = {"passed": False, "value": None, "limit": None, "detail":
                                         f"Not opened: {'this hypothesis' if p['same'] else 'a near-variant, hypothesis ' + str(p['hypothesis_id']) + ','} "
                                         f"was already tested on this holdout in job {p['job_id']}. Data already used to judge an idea cannot confirm it; "
                                         "it needs new data. Keep it as a research observation to test it on sessions it has not seen."}
                r["rule"] = None
            elif i not in through:
                r["gates"]["holdout"] = {"passed": None, "value": None, "limit": None, "detail":
                                         "Not opened: a stronger or near-identical candidate went first, to preserve the holdout." if i in ready
                                         else "Not opened: an earlier gate failed."}
                r["rule"] = None
            else:
                rule = self._learn(spec, np.concatenate([self.split.discovery, self.split.validation]))
                h = self.trades(rule, self.split.holdout)
                s = summary(h.net, h.gross, h.day, len(self.split.holdout))
                s["interval"] = bootstrap_mean(h.net, h.day, cfg.bootstrap, cfg.seed)
                s["gross_interval"] = bootstrap_mean(h.gross, h.day, cfg.bootstrap, cfg.seed)
                ev["holdout"] = s
                ev["equity"] += _equity(h, "holdout", ev["equity"][-1]["net"] if ev["equity"] else 0.0)
                limit = cfg.holdout_alpha / looks
                r["gates"]["holdout"] = _gate((s["net"] or 0) > 0 and s["p"] <= limit, s["p"], limit,
                                              f"{(s['net'] or 0):+.1f} bps per trade over {s['trades']} trades, p {_p(s['p'], 4)}. "
                                              f"The limit is {limit:.4f}, because {looks} hypotheses have now been shown this holdout.")
                oos = Trades.join([v, h])
                sess = len(self.split.validation) + len(self.split.holdout)
                o = summary(oos.net, oos.gross, oos.day, sess)
                o["interval"] = bootstrap_mean(oos.net, oos.day, cfg.bootstrap, cfg.seed)
                o["std"] = float(oos.net.std())
                o["trades_per_session"] = len(oos.ts) / sess
                ev["out_of_sample"] = o
                r["rule"] = rule
                r["oos"] = oos
                # Rank on the pessimistic end of the estimate, scaled by how often it trades.
                r["score"] = o["interval"]["low"] * o["trades_per_session"]
            order = [k for k, _ in GATES]
            r["gates"] = [{"key": k, "name": LABEL[k], **r["gates"][k]} for k in order]
            r["failed_gate"] = next((x["key"] for x in r["gates"] if x["passed"] is False), None)
            r["accepted"] = all(x["passed"] for x in r["gates"])
            r["status"] = "accepted" if r["accepted"] else "held" if i in ready and i not in through and i not in blocked else "rejected"


def _p(v: float, d: int = 3) -> str:
    return f"below {10 ** -d:.{d}f}" if v < 10 ** -d else f"{v:.{d}f}"


def _gate(ok, value, limit, detail) -> dict:
    num = lambda x: None if x is None else float(x)
    return {"passed": bool(ok), "value": num(value), "limit": num(limit), "detail": detail}


def _fold(sessions, t: Trades) -> dict:
    return {"from": str(sessions[0])[:10], "to": str(sessions[-1])[:10], "trades": len(t.ts),
            "net": float(t.net.mean()) if len(t.ts) else None}


def _equity(t: Trades, period: str, start: float = 0.0) -> list[dict]:
    if not len(t.ts):
        return []
    d = pd.Series(t.net, index=t.day).groupby(level=0).sum().cumsum() + start
    return [{"date": str(k)[:10], "net": round(float(v), 2), "period": period} for k, v in d.items()]


def _already_seen(spec: dict, sig: str | None, seen: list) -> dict | None:
    """An earlier hypothesis tested on an overlapping holdout that is this one, or a close variant of it."""
    for p in seen:
        if sig is not None and p["signature"] == sig:
            return {**{k: p[k] for k in ("job_id", "hypothesis_id")}, "same": True}
        if p.get("spec") and p["spec"].get("direction") == spec["direction"] and \
                similarity.condition_similarity(spec, p["spec"]) >= similarity.LINK_CONDITIONS:
            return {**{k: p[k] for k in ("job_id", "hypothesis_id")}, "same": False}
    return None

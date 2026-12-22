"""Runs one discovery job from raw data to accepted strategies."""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sqlalchemy import func, select, update

from . import costs
from .config import PEER, ResearchConfig
from .data.store import DataError, drop_short_sessions, load_dataset, load_snapshots
from .db import HoldoutLook, Hypothesis, Job, Pattern, Strategy, now_ist
from .discovery import engines
from .discovery.scorer import coverage, score_all, shortlist
from .execution import CostModel
from .features.engine import WARMUP_SESSIONS, _base, audit_lookahead, compute, module_of
from .strategy import spreads
from .strategy.rules import forward_returns, freeze, mask, signature, title
from .validation.gates import Evaluator
from .validation.splits import main_split, rows, sessions_of
from .validation.stats import daily_t

MIN_SESSIONS = 250
QUESTIONS = Path(os.environ.get("ALPHA_QUESTIONS", Path(__file__).parent.parent / "config" / "questions.yaml"))


def load_questions() -> list[dict]:
    if not QUESTIONS.exists():
        return []
    out = []
    for item in yaml.safe_load(QUESTIONS.read_text()) or []:
        for t in item["terms"]:
            if not (0 <= t["lo"] < t["hi"] <= 1):
                raise DataError(f"questions.yaml, '{item['name']}': lo and hi must satisfy 0 <= lo < hi <= 1")
        out.append({"name": item["name"], "terms": [engines.q(t["f"], t["lo"], t["hi"]) for t in item["terms"]]})
    return out


def cost_series(fut: pd.DataFrame, cfg: ResearchConfig, today: date) -> np.ndarray:
    price = fut.close.to_numpy()
    if cfg.cost_mode == "current":
        # Charges are close to linear in price, so price the ends and interpolate.
        grid = np.linspace(price.min(), price.max() + 1, 50)
        c = [costs.futures_cost_bps(p, cfg.symbol, today, cfg.lots, cfg.slippage_bps) for p in grid]
        return np.interp(price, grid, c)
    days = fut.index.date
    return np.array([costs.futures_cost_bps(p, cfg.symbol, d, cfg.lots, cfg.slippage_bps) for p, d in zip(price, days)])


class Runner:
    def __init__(self, sessions, job_id: int):
        self.S, self.id = sessions, job_id
        with sessions() as s:
            job = s.get(Job, job_id)
            opts = dict(job.config)
        self.start, self.end = opts.pop("start", None), opts.pop("end", None)
        self.cfg = ResearchConfig.from_dict({**opts, "symbol": job.symbol})

    def report(self, stage: str, progress: float, **kw):
        with self.S() as s:
            job = s.get(Job, self.id)
            job.stage, job.progress = stage, float(progress)
            for k, v in kw.items():
                setattr(job, k, v)
            s.commit()

    def pattern(self, engine, name, detail, data):
        with self.S() as s:
            s.add(Pattern(job_id=self.id, engine=engine, title=name, detail=detail, data=data))
            s.commit()

    def run(self) -> dict:
        self.report("Loading market data", .02, status="running", pid=os.getpid())
        try:
            out = self._run()
            self.report("Finished", 1.0, status="done", summary=out, finished_at=now_ist())
            return out
        except Exception as e:
            self.report("Stopped", 0, status="failed", error=f"{type(e).__name__}: {e}", finished_at=now_ist())
            raise

    def _run(self) -> dict:
        cfg, today = self.cfg, now_ist().date()
        with self.S() as s:
            ds = load_dataset(s, cfg.symbol, PEER[cfg.symbol], _ts(self.start), _ts(self.end, True))
        ds, special = drop_short_sessions(ds, cfg.min_session_bars)
        if ds.synthetic and len(ds.sources) > 1:
            raise DataError("Simulated and real bars are mixed in the database. Run `purge-synthetic` first.")
        n = len(sessions_of(ds.fut.index))
        if n < MIN_SESSIONS:
            raise DataError(f"{cfg.symbol} has {n} sessions of futures data; at least {MIN_SESSIONS} are needed to split it honestly.")

        self.report("Computing market characteristics", .06)
        feats = compute(ds)
        self.report("Checking every characteristic for look-ahead", .10)
        audit = audit_lookahead(ds, feats, seed=cfg.seed)
        feats = feats.drop(columns=list(audit["leaking"]))
        with self.S() as s:
            model = CostModel.from_db(s, cfg.symbol, cfg, today, feats)
        cost = {h: model.round_trip(ds.fut, feats, h)[0] for h in cfg.horizons}
        split = main_split(feats.index, cfg.discovery_frac, cfg.validation_frac, cfg.embargo_sessions, WARMUP_SESSIONS)

        # From here until the evaluator, nothing outside the discovery period is visible.
        d = rows(feats.index, split.discovery)
        disc, dcost = feats[d], {h: c[d] for h, c in cost.items()}
        disc = disc.loc[:, disc.notna().mean() > .2]
        fwd = {h: forward_returns(ds.fut, h)[d] for h in cfg.horizons}
        r = _base(ds.fut)["r"].to_numpy()[d]
        peer_r = _base(ds.peer)["r"].reindex(ds.fut.index).to_numpy()[d] if len(ds.peer) else None

        proposals: list[tuple[str, list]] = []
        questions = [q for q in load_questions() if all(t["f"] in disc for t in q["terms"])]
        proposals += [("question", q["terms"]) for q in questions]
        for i, name in enumerate(cfg.engines):
            self.report(f"Searching: {name} engine", .15 + .06 * i)
            extra = {"r": r, "peer_r": peer_r} if name == "timeseries" else {}
            specs = getattr(engines, name)(disc, fwd, cfg, self.pattern, **extra)
            proposals += [(name, t) for t in specs]
        proposals = _unique(proposals)
        for q in questions:
            self._answer(q, disc, fwd, dcost)

        self.report("Scoring every hypothesis", .48)
        scores = score_all(proposals, disc, fwd, dcost, cfg, lambda p: self.report("Scoring every hypothesis", .48 + .2 * p))
        if scores.empty:
            raise DataError("No condition occurred often enough to test.")
        chosen = shortlist(scores, proposals, disc, cfg, set(range(len(questions))))
        cover = coverage(scores, chosen, disc, fwd, dcost)

        ev = Evaluator(ds.fut, feats, model, split, cfg, audit)
        specs, results, meta = [], [], []
        for k, row in enumerate(chosen.itertuples()):
            if k % 5 == 0:
                self.report(f"Validating candidate {k + 1} of {len(chosen)}", .70 + .2 * k / len(chosen))
            spec = {"terms": proposals[row.proposal][1], "direction": int(row.direction), "horizon": int(row.horizon)}
            info = {"trials": len(scores), "q": float(row.q_excess), "p": float(row.p_excess), "t": float(row.t_excess), "t_gross": float(row.t_gross), "t_net": float(row.t_net), "rows": int(row.rows),
                    "days": int(row.days), "gross": float(row.gross_bps), "net": float(row.gross_bps - np.nanmean(dcost[int(row.horizon)]))}
            specs.append(spec)
            meta.append((row.engine, info))
            results.append(ev.examine(spec, info))

        self.report("Opening the holdout for survivors", .92)
        sigs = [signature(cfg.symbol, s_) for s_ in specs]
        ev.finish(specs, results, lambda ids: self._open_holdout([sigs[i] for i in ids], split), self._seen(split), sigs)

        self.report("Saving evidence", .95)
        accepted = self._save(ds, specs, meta, results, today)
        fams = ev.families["families"]
        funnel = [{"stage": "Hypotheses tested", "count": len(scores)},
                  {"stage": "Looked profitable in discovery", "count": int((scores.p_net < .05).sum())},
                  {"stage": "Sent to validation", "count": len(specs)},
                  {"stage": "Independent families among them", "count": len(fams)},
                  {"stage": "Passed every earlier gate", "count": sum(x["status"] == "held" or x["gates"][-1]["passed"] is not None for x in results)},
                  {"stage": "Opened the holdout", "count": sum(x["gates"][-1]["passed"] is not None for x in results)},
                  {"stage": "Accepted", "count": accepted}]
        by_gate: dict = {}
        for x in results:
            if x["failed_gate"]:
                by_gate[x["failed_gate"]] = by_gate.get(x["failed_gate"], 0) + 1
        span = lambda a: [str(a[0])[:10], str(a[-1])[:10], len(a)]
        return {"funnel": funnel, "failed_at": by_gate, "synthetic": ds.synthetic, "sessions": n, "features": int(feats.shape[1]),
                "dropped_for_lookahead": sorted(audit["leaking"]), "audit_moments": audit["moments_checked"],
                "engines": {k: int(v) for k, v in scores.engine.value_counts().items()}, "coverage": cover, "prior_runs": self._prior_runs(split), "special_sessions": special,
                "families": {"count": len(fams), "candidates": len(specs), "largest": max((f["size"] for f in fams), default=0)},
                "modules": sorted({module_of(f) for f in feats}), "cost_bps": float(np.mean([np.nanmean(c) for c in cost.values()])), "execution": model.describe(),
                "cost_by_horizon": {int(h) * 5: float(np.nanmean(c)) for h, c in cost.items()},
                "cost_breakdown": {**costs.futures_breakdown(float(np.median(ds.fut.close)), cfg.symbol, today if cfg.cost_mode == "current"
                                   else ds.fut.index[-1].date(), cfg.lots, cfg.slippage_bps),
                                   **({"slippage": float(np.mean([np.nanmean(model.round_trip(ds.fut, feats, h)[1]) for h in cfg.horizons]))} if model.measured else {}),
                                   "spread_source": "measured" if model.measured else "assumed"},
                "periods": {"discovery": span(split.discovery), "validation": span(split.validation), "holdout": span(split.holdout)}}

    def _answer(self, question, disc, fwd, cost):
        """Answer a user's question as a plain table, using the discovery period only."""
        rule = freeze({"terms": question["terms"]}, disc)
        base = mask(rule, disc)
        lvl = disc["vol_level"]
        cuts = {"All market conditions": np.ones(len(disc), bool), "Volatile markets": (lvl > lvl.quantile(2 / 3)).to_numpy(),
                "Calm markets": (lvl < lvl.quantile(1 / 3)).to_numpy(), "Morning (before 12:00)": disc.index.hour < 12,
                "Afternoon": disc.index.hour >= 12}
        out, day, c = [], disc.index.normalize().to_numpy(), float(np.mean([np.nanmean(x) for x in cost.values()]))
        for name, m in cuts.items():
            for h in self.cfg.horizons:
                ok = base & m & ~np.isnan(fwd[h])
                mean, t, k = daily_t(fwd[h][ok] * 1e4, day[ok])
                enough = ok.sum() >= 30 and k >= 15
                verdict = "Too few cases" if not enough else "No meaningful edge" if abs(t) < 2 else \
                    ("Rises" if mean > 0 else "Falls") + (", more than costs" if abs(mean) > c else ", but less than costs")
                out.append({"condition": name, "minutes": h * 5, "cases": int(ok.sum()), "days": k, "mean_bps": mean, "t": t, "verdict": verdict})
        self.pattern("question", question["name"], f"Average move afterwards, discovery period only. A round trip costs about {c:.1f} bps.", {"answers": out})

    def _seen(self, split) -> list[dict]:
        """Hypotheses from earlier jobs that were shown a holdout overlapping this one."""
        a, b = (pd.Timestamp(x).to_pydatetime() for x in (split.holdout[0], split.holdout[-1]))
        L, H = HoldoutLook, Hypothesis
        with self.S() as s:
            rows = s.execute(select(L.signature, L.job_id, H.id, H.spec).join(H, (H.signature == L.signature) & (H.job_id == L.job_id))
                             .where(L.symbol == self.cfg.symbol, L.start <= b, L.end >= a, L.job_id != self.id)).all()
        return [{"signature": r[0], "job_id": r[1], "hypothesis_id": r[2], "spec": r[3]} for r in rows]

    def _prior_runs(self, split) -> list[dict]:
        """Earlier jobs that searched overlapping data, and which settings have changed since."""
        mine = {k: v for k, v in self.cfg.to_dict().items() if k != "symbol"}
        out = []
        with self.S() as s:
            for j in s.scalars(select(Job).where(Job.symbol == self.cfg.symbol, Job.status == "done", Job.id != self.id).order_by(Job.id)):
                per = (j.summary or {}).get("periods") or {}
                if not per.get("discovery") or str(per["discovery"][0]) > str(split.holdout[-1])[:10]:
                    continue
                theirs = {k: v for k, v in (j.config or {}).items() if k not in ("start", "end")}
                changed = {k: [theirs.get(k), mine.get(k)] for k in sorted(set(mine) | set(theirs)) if theirs.get(k) != mine.get(k) and k in theirs}
                out.append({"job": j.id, "created": j.created_at.isoformat() if j.created_at else None, "changed": changed})
        return out

    def _open_holdout(self, sigs: list[str], split) -> int:
        """Record each look, then return how many distinct hypotheses have ever seen this holdout."""
        a, b = (pd.Timestamp(x).to_pydatetime() for x in (split.holdout[0], split.holdout[-1]))
        L = HoldoutLook
        with self.S() as s:
            overlap = (L.symbol == self.cfg.symbol, L.start <= b, L.end >= a)
            seen = set(s.execute(select(L.signature, L.start, L.end).where(L.symbol == self.cfg.symbol)).all())
            for g in dict.fromkeys(sigs):
                if (g, a, b) not in seen:
                    s.add(L(symbol=self.cfg.symbol, signature=g, start=a, end=b, job_id=self.id))
            s.commit()
            return s.scalar(select(func.count(func.distinct(L.signature))).where(*overlap))

    def _save(self, ds, specs, meta, results, today) -> int:
        cfg, accepted = self.cfg, 0
        snaps = None
        with self.S() as s:
            saved = []
            for spec, (engine, info), r in zip(specs, meta, results):
                sig = signature(cfg.symbol, spec)
                h = Hypothesis(job_id=self.id, signature=sig, symbol=cfg.symbol, engine=engine, title=title(spec), spec=spec,
                               status=r["status"], failed_gate=r["failed_gate"], discovery=info,
                               evidence={**r["evidence"], "gates": r["gates"]}, score=r.get("score"))
                s.add(h)
                saved.append(h)
                if not r["accepted"]:
                    continue
                accepted += 1
                s.flush()
                if snaps is None:
                    snaps = load_snapshots(s, cfg.symbol, _ts(self.start), _ts(self.end, True))
                oos = r["oos"]
                rep = spreads.replay(oos.ts, spec["direction"], spec["horizon"], ds.fut, snaps, cfg.symbol, today, cfg.lots) if len(snaps) else {}
                rule = {**r["rule"], "costs": {"slippage_bps": cfg.slippage_bps, "lots": cfg.lots, "mode": cfg.cost_mode,
                                               "spread_source": cfg.spread_source, "impact_bps": cfg.impact_bps}}
                last = s.scalar(select(func.max(Strategy.version)).where(Strategy.signature == sig)) or 0
                # A re-discovered rule replaces its older version, unless that one is already being paper traded.
                s.execute(update(Strategy).where(Strategy.signature == sig, Strategy.status == "approved").values(status="retired"))
                s.add(Strategy(hypothesis_id=h.id, signature=sig, version=last + 1, symbol=cfg.symbol, title=h.title, rule=rule,
                               spread_replay=rep, expectancy=r["evidence"]["out_of_sample"], score=r["score"], synthetic=ds.synthetic))
            s.flush()
            ids = [h.id for h in saved]
            for h in saved:
                f = dict(h.evidence["family"])
                f["lead_id"] = ids[f.pop("lead_index")]
                f["member_ids"] = [ids[i] for i in f.pop("members_index")]
                h.evidence = {**h.evidence, "family": f}
            s.commit()
        return accepted


def _unique(proposals):
    seen, out = set(), []
    for e, terms in proposals:
        key = tuple(sorted((t["model"]["kind"], t["state"], 0) if "state" in t else (t["f"], t["lo"], t["hi"]) for t in terms))
        if key not in seen:
            seen.add(key)
            out.append((e, terms))
    return out


def _ts(x, end=False):
    if not x:
        return None
    t = pd.Timestamp(x)
    return (t + pd.Timedelta(hours=23, minutes=59) if end and t == t.normalize() else t).to_pydatetime()


def create_job(session, symbol: str, options: dict | None = None) -> Job:
    options = dict(options or {})
    window = {k: options.pop(k) for k in ("start", "end") if options.get(k)}
    for k, v in window.items():
        try:
            pd.Timestamp(v)
        except ValueError:
            raise ValueError(f"{k} is not a date: {v}")
    cfg = ResearchConfig.from_dict({**options, "symbol": symbol})
    job = Job(symbol=symbol, config={**{k: v for k, v in cfg.to_dict().items() if k != "symbol"}, **window})
    session.add(job)
    session.commit()
    return job

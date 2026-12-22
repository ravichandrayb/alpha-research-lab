"""Research diagnosis: why a job's candidates failed, investigated rather than re-searched.

It never opens the holdout. Every figure comes from the job's own discovery and validation
sessions, with each rule's cut-offs learned on discovery only, exactly as the job did. Results
in discovery sessions are in-sample and labelled as such.

Five parts:
  1. Family periods: does any family earn before costs repeatedly, or only in a few episodes,
     and do different families earn in the same episodes?
  2. Trade-level cost audit, with a cost sensitivity table.
  3. Stability: is a poor result changing expectancy, or too few observations to tell?
  4. Family deduplication audit, including checks that the family bookkeeping is consistent.
  5. Data coverage: missing bars, short sessions, contract rolls, outliers, signals lost to gaps.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sqlalchemy import select

from . import costs
from .config import BARS_PER_SESSION, PEER, ResearchConfig
from .data.store import drop_short_sessions, load_dataset
from .db import Hypothesis, Job, now_ist
from .execution import CostModel, bucket_label, bucket, vol_regime
from .features.engine import compute
from .research import _ts
from .strategy.rules import forward_returns, freeze, mask, take_trades
from .validation import similarity
from .validation.stats import benjamini_hochberg, daily_t

Z = 1.645
VOL = {0: "Calm", 1: "Normal", 2: "Volatile"}


@dataclass
class Context:
    job: Job
    cfg: ResearchConfig
    fut: pd.DataFrame
    feats: pd.DataFrame
    disc: np.ndarray
    val: np.ndarray
    model: CostModel
    hyps: list
    peer: pd.DataFrame
    spot: pd.Series
    famno: dict = field(default_factory=dict)
    members: dict = field(default_factory=dict)
    leads_by_family: dict = field(default_factory=dict)


def _sessions(index, a, b):
    days = np.unique(index.normalize().to_numpy())
    return days[(days >= np.datetime64(a)) & (days <= np.datetime64(b))]


def load(session, job_id: int) -> Context:
    job = session.get(Job, job_id)
    if job is None or job.status != "done":
        raise ValueError("Diagnose a finished job.")
    opts = {k: v for k, v in job.config.items() if k not in ("start", "end")}
    cfg = ResearchConfig.from_dict({**opts, "symbol": job.symbol})
    per = (job.summary or {}).get("periods") or {}
    if not per:
        raise ValueError("This job has no recorded periods.")
    # Load only up to the end of validation: the holdout stays sealed.
    end = pd.Timestamp(per["validation"][1]) + pd.Timedelta(hours=23, minutes=59)
    ds = load_dataset(session, job.symbol, PEER[job.symbol], _ts(job.config.get("start")), end.to_pydatetime())
    # Rebuild exactly the data the job saw: jobs from before special sessions were set aside kept them.
    ds, _ = drop_short_sessions(ds, int(job.config.get("min_session_bars", 0)))
    feats = compute(ds)
    disc = _sessions(feats.index, per["discovery"][0], per["discovery"][1])
    val = _sessions(feats.index, per["validation"][0], per["validation"][1])
    model = CostModel.from_db(session, job.symbol, cfg, now_ist().date(), feats)
    hyps = list(session.scalars(select(Hypothesis).where(Hypothesis.job_id == job_id).order_by(Hypothesis.id)))
    return Context(job, cfg, ds.fut, feats, disc, val, model, hyps, ds.peer, ds.fut["spot"])


def trades(ctx: Context, spec: dict, sessions: np.ndarray | None = None) -> pd.DataFrame:
    """Every trade of `spec` in discovery and validation, with its cost split into parts."""
    idx = ctx.feats.index
    rule = freeze(spec, ctx.feats[np.isin(idx.normalize().to_numpy(), ctx.disc)])
    sessions = np.concatenate([ctx.disc, ctx.val]) if sessions is None else sessions
    r = np.isin(idx.normalize().to_numpy(), sessions)
    sub = ctx.feats[r]
    h = spec["horizon"]
    fwd = forward_returns(ctx.fut, h)[r] * 1e4
    i = take_trades(mask(rule, sub), fwd, h)
    pos = np.flatnonzero(r)[i]
    n = len(idx)
    ts = idx[pos]
    entry, leave = idx[np.minimum(pos + 1, n - 1)], idx[np.minimum(pos + 1 + h, n - 1)]
    cuts = ctx.model.vol_cuts
    reg = vol_regime(ctx.feats["vol_level"].iloc[pos], cuts) if cuts is not None else np.full(len(pos), -1)
    fixed = ctx.model.fixed(ctx.fut.close.to_numpy()[pos])
    eh, xh = ctx.model.half_spread(entry, reg), ctx.model.half_spread(leave, reg)
    gross = spec["direction"] * fwd[i]
    trend = np.where(ctx.feats["price_trend_375"].to_numpy()[pos] >= 0, "rising", "falling") if "price_trend_375" in ctx.feats else np.full(len(pos), "")
    df = pd.DataFrame({"ts": ts, "entry": entry, "exit": leave, "gross": gross, "fixed": fixed, "entry_half": eh, "exit_half": xh,
                       "regime": [f"{VOL.get(int(g), 'Unknown')}, {t}" for g, t in zip(reg, trend)], "vol": reg})
    df["cost"] = df.fixed + df.entry_half + df.exit_half
    df["net"] = df.gross - df.cost
    df["period"] = np.where(np.isin(ts.normalize().to_numpy(), ctx.val), "validation", "discovery")
    df["month"] = ts.strftime("%Y-%m")
    df["day"] = ts.normalize()
    return df


def _t(values, days):
    m, t, k = daily_t(np.asarray(values, float), np.asarray(days))
    return m, t, k


# ---------------------------------------------------------------- 1. family periods
def family_periods(ctx: Context, leads: list, tr: dict) -> dict:
    months = sorted({m for h in leads for m in tr[h.id].month})
    rows = []
    for h in leads:
        t = tr[h.id]
        v = t[t.period == "validation"]
        by_m = t.groupby("month").agg(gross=("gross", "mean"), n=("gross", "size"), total=("gross", "sum"))
        vm = v.groupby("month").agg(gross=("gross", "mean"), n=("gross", "size"))
        judged = vm[vm.n >= 5]
        pos = float((judged.gross > 0).mean()) if len(judged) else None
        mg, mt, _ = _t(v.gross, v.day) if len(v) else (None, None, 0)
        tot = by_m.total[by_m.total > 0].sort_values(ascending=False)
        top2 = float(tot.head(2).sum() / tot.sum()) if tot.sum() > 0 else None
        reg = v.groupby("regime").agg(gross=("gross", "mean"), n=("gross", "size")).reset_index()
        if len(v) < 20:
            verdict = "Too few validation trades to judge"
        elif mt is not None and mt > Z and pos is not None and pos >= .6:
            verdict = "Repeatable before costs"
        elif top2 is not None and top2 > .6:
            verdict = "Episodic: most before-cost profit from two months"
        else:
            verdict = "Not repeatable before costs"
        rows.append({"family": _fam(ctx, h), "lead_id": h.id, "title": h.title, "verdict": verdict,
                     "validation_gross": mg, "validation_t": mt, "validation_trades": int(len(v)),
                     "months_positive": pos, "months_judged": int(len(judged)), "top2_share": top2,
                     "by_month": {m: {"gross": float(by_m.gross.get(m)), "n": int(by_m.n.get(m)),
                                      "period": "validation" if m in set(v.month) else "discovery"} for m in by_m.index},
                     "by_regime": [{"regime": x.regime, "gross": float(x.gross), "n": int(x.n)} for x in reg.itertuples()]})
    # Do different families earn in the same episodes? Monthly gross, months where both traded at least 3 times.
    pairs, mat = [], pd.DataFrame({r["lead_id"]: {m: d["gross"] for m, d in r["by_month"].items() if d["n"] >= 3} for r in rows})
    for i, a in enumerate(mat.columns):
        for b in mat.columns[i + 1:]:
            both = mat[[a, b]].dropna()
            if len(both) >= 6:
                pairs.append(float(np.corrcoef(both[a], both[b])[0, 1]))
    good = {m: sum(1 for r in rows if r["by_month"].get(m, {}).get("n", 0) >= 3 and r["by_month"][m]["gross"] > 0) for m in months}
    return {"families": rows, "months": months, "mean_correlation": float(np.mean(pairs)) if pairs else None, "pairs": len(pairs),
            "families_positive_by_month": good}


# ---------------------------------------------------------------- 2. cost audit
def cost_audit(ctx: Context, leads: list, tr: dict) -> dict:
    cfg = ctx.cfg
    measured = ctx.model.measured
    rows, all_v = [], []
    for h in leads:
        v = tr[h.id][lambda d: d.period == "validation"]
        if v.empty:
            continue
        all_v.append(v)
        fixed = v.fixed.mean()
        case = {"fixed_only": v.gross.mean() - fixed, "assumed": v.gross.mean() - fixed - 2 * cfg.slippage_bps}
        if measured:
            case["measured"] = v.net.mean()
        first = (v.entry.dt.hour * 60 + v.entry.dt.minute < 9 * 60 + 45).mean()
        last = (v.exit.dt.hour * 60 + v.exit.dt.minute >= 15 * 60).mean()
        rows.append({"family": _fam(ctx, h), "lead_id": h.id, "trades": int(len(v)), "gross": float(v.gross.mean()),
                     "fixed": float(fixed), "entry_half": float(v.entry_half.mean()), "exit_half": float(v.exit_half.mean()),
                     "net": {k: float(x) for k, x in case.items()}, "flipped_by_cost": float(((v.gross > 0) & (v.net <= 0)).mean()),
                     "gross_positive": float((v.gross > 0).mean()), "entries_first_30m": float(first), "exits_last_30m": float(last)})
    v = pd.concat(all_v) if all_v else pd.DataFrame()
    b = costs.futures_breakdown(float(ctx.fut.close.median()), ctx.job.symbol, now_ist().date(), cfg.lots, cfg.slippage_bps)
    cases = [{"case": "Statutory and brokerage only", "cost": b["statutory"] + b["brokerage"],
              "note": "Sensitivity check only: no spread at all is not achievable."},
             {"case": "Current assumption", "cost": b["total"], "note": f"Adds {2 * cfg.slippage_bps:g} bps assumed for spread and impact."}]
    q = ctx.model.describe()
    if measured:
        cases.append({"case": "Measured spread", "cost": float(v.cost.mean()) if len(v) else None,
                      "note": f"From {q['quotes']:,} recorded quotes over {q['sessions']} sessions, at each trade's entry and exit time, plus impact."})
    else:
        cases.append({"case": "Measured spread", "cost": None,
                      "note": f"Not available yet: {q['quotes']:,} quotes recorded; {cfg.min_quotes:,} over {cfg.min_quote_sessions} sessions are needed."})
    gross = float(v.gross.mean()) if len(v) else None
    for c in cases:
        c["leads_positive"] = (sum(1 for r in rows if (r["gross"] - c["cost"]) > 0) if c["cost"] is not None else None)
        c["average_net"] = (gross - c["cost"]) if gross is not None and c["cost"] is not None else None
    return {"leads": rows, "cases": cases, "average_gross": gross, "measured": measured, "execution": q}


# ---------------------------------------------------------------- 3. stability
def stability(ctx: Context, h, t: pd.DataFrame, blocks: int = 5) -> dict:
    """Validation split into blocks, as walk-forward does. Cochran's Q asks whether the block
    averages differ by more than their own noise: if so, expectancy is changing over time."""
    v = t[t.period == "validation"]
    parts = np.array_split(ctx.val, blocks)
    stats = []
    for p in parts:
        b = v[v.day.isin(pd.DatetimeIndex(p))]
        if len(b) >= 3:
            m, tt, k = _t(b.gross, b.day)
            se = abs(m / tt) if tt else float(b.gross.std(ddof=1) / math.sqrt(len(b)))
            stats.append((m, se, len(b)))
        else:
            stats.append((float(b.gross.mean()) if len(b) else None, None, len(b)))
    usable = [(m, se) for m, se, n in stats if se and se > 0]
    out = {"id": h.id, "trades": int(len(v)), "blocks": [{"gross": m, "trades": n} for m, _, n in stats], "q_p": None}
    if len(usable) >= 3:
        w = np.array([1 / se ** 2 for _, se in usable])
        m = np.array([x for x, _ in usable])
        pooled = float((w * m).sum() / w.sum())
        q = float((w * (m - pooled) ** 2).sum())
        out["q_p"] = float(chi2.sf(q, len(usable) - 1))
        out["pooled_se"] = float(math.sqrt(1 / w.sum()))
    thin = sum(1 for _, _, n in stats if n < 5)
    cost = float(v.cost.mean()) if len(v) else None
    if len(v) < ctx.cfg.min_trades or thin > blocks // 2:
        key = "Insufficient observations"
    elif out["q_p"] is not None and out["q_p"] < .10:
        key = "Changing expectancy"
    elif out.get("pooled_se") and cost and 2 * Z * out["pooled_se"] > cost:
        key = "Too imprecise to judge"
    else:
        key = "Stable"
    out["verdict"] = key
    return out


# ---------------------------------------------------------------- 4. deduplication audit
def dedup(ctx: Context, tr: dict) -> dict:
    byid = {h.id: h for h in ctx.hyps}
    fams: dict = {}
    for h in ctx.hyps:
        f = (h.evidence or {}).get("family")
        if f:
            fams.setdefault(f["family"], []).append(h)
    checks, rows = [], []
    ok = lambda name, passed, detail: checks.append({"check": name, "passed": bool(passed), "detail": detail})
    leads_all = [h for h in ctx.hyps if (h.evidence or {}).get("family", {}).get("lead")]
    ok("Every family has exactly one lead", all(sum(m.evidence["family"]["lead"] for m in ms) == 1 for ms in fams.values()),
       f"{len(fams)} families, {len(leads_all)} leads.")
    ok("Every lead is a member of its own family", all(m.evidence["family"]["lead_id"] in m.evidence["family"]["member_ids"] for ms in fams.values() for m in ms), "")
    ok("Members agree on their lead and membership", all(len({m.evidence["family"]["lead_id"] for m in ms}) == 1 and
                                                       all(set(m.evidence["family"]["member_ids"]) == {x.id for x in ms} for m in ms) for ms in fams.values()), "")
    strongest = all(max(ms, key=lambda m: m.discovery["t"]).id == ms[0].evidence["family"]["lead_id"] or
                    math.isclose(max(m.discovery["t"] for m in ms), byid[ms[0].evidence["family"]["lead_id"]].discovery["t"])
                    for ms in fams.values())
    ok("Each lead has the strongest discovery evidence in its family", strongest, "Leads are chosen on discovery data, before validation.")
    ok("Family size equals 1 + variants", all(ms[0].evidence["family"]["size"] == len(ms) for ms in fams.values()),
       "A family with no variants is an idea no other candidate resembled.")
    # Variants must be similar to their lead (not merely to another variant), and singletons similar to no lead.
    disc = {i: t[t.period == "discovery"] for i, t in tr.items()}
    def link(a, b):
        ha, hb = byid[a], byid[b]
        ta, tb = set(disc[a].ts), set(disc[b].ts)
        small = min(len(ta), len(tb))
        ov = len(ta & tb) / small if small else 0.0
        da, db = disc[a].groupby("day").gross.sum(), disc[b].groupby("day").gross.sum()
        both = pd.concat([da, db], axis=1, sort=True).fillna(0.0)
        corr = float(np.corrcoef(both.iloc[:, 0], both.iloc[:, 1])[0, 1]) if len(both) > 2 and both.std().min() > 0 else 0.0
        cond = similarity.condition_similarity(ha.spec, hb.spec)
        same = ha.spec["direction"] == hb.spec["direction"]
        linked = same and (cond >= similarity.LINK_CONDITIONS or ov >= similarity.LINK_OVERLAP or corr >= similarity.LINK_CORR)
        return {"conditions": cond, "overlap": ov, "correlation": corr, "linked": linked}
    bad_variant, bad_single = [], []
    for k, ms in sorted(fams.items()):
        lead = ms[0].evidence["family"]["lead_id"]
        bad_variant += [m.id for m in ms if m.id != lead and not link(lead, m.id)["linked"]]
    singles = [ms[0] for ms in fams.values() if len(ms) == 1]
    for s in singles:
        for l in leads_all:
            if l.id != s.id and l.discovery["t"] >= s.discovery["t"] and link(l.id, s.id)["linked"]:
                bad_single.append(s.id)
                break
    ok("Every variant is directly similar to its lead", not bad_variant, f"Not similar: {bad_variant}" if bad_variant else "")
    ok("No stand-alone idea should have joined a stronger lead", not bad_single, f"Should have joined: {bad_single}" if bad_single else "")
    return {"checks": checks, "recorded_not_similar": bad_variant}


# ---------------------------------------------------------------- family repair
def _fam(ctx, h) -> int:
    return ctx.famno[h.id]


def refamily(ctx: Context, hyps: list, tr: dict) -> dict:
    """Rebuild the job's families with the current, corrected rule (direct similarity to the lead,
    correlation over days at least one of the pair traded), on discovery data only, and compare
    with the families the job recorded. Downstream sections use the rebuilt families."""
    disc = [SimpleNamespace(ts=tr[h.id][tr[h.id].period == "discovery"].ts.to_numpy(),
                            gross=tr[h.id][tr[h.id].period == "discovery"].gross.to_numpy()) for h in hyps]
    specs = [h.spec for h in hyps]
    fam = similarity.families(specs, disc, [h.discovery["t"] for h in hyps])
    link = similarity.linker(specs, disc)
    new_lead = {hyps[i].id: hyps[f["lead"]].id for i, f in fam["member"].items()}
    old_lead = {h.id: h.evidence["family"].get("lead_id") for h in hyps}
    moved = [{"id": i, "recorded_lead": old_lead[i], "rebuilt_lead": new_lead[i]} for i in new_lead if old_lead[i] != new_lead[i]]
    # Transitive-only resemblance: similar to a variant of another family but not to that family's lead.
    # These are reported, never merged: a chain A-B-C does not make A and C the same idea.
    transitive = []
    for i, h in enumerate(hyps):
        for f in fam["families"]:
            if f["lead"] == i or i in f["members"] or link(f["lead"], i)[0]:
                continue
            via = [hyps[j].id for j in f["members"] if j != f["lead"] and link(j, i)[0]]
            if via:
                transitive.append({"id": h.id, "family": f["family"], "lead": hyps[f["lead"]].id, "via": via})
    leads = [hyps[f["lead"]] for f in fam["families"]]
    ctx.famno = {hyps[i].id: f["family"] for i, f in fam["member"].items()}
    ctx.members = {f["family"]: [hyps[j] for j in f["members"]] for f in fam["families"]}
    ctx.leads_by_family = {f["family"]: hyps[f["lead"]].id for f in fam["families"]}
    links = {}
    for f in fam["families"]:
        for j in f["members"]:
            if j != f["lead"]:
                ok, x = link(f["lead"], j)
                links[hyps[j].id] = {"conditions": x["conditions"], "overlap": x["overlap"], "correlation": x["correlation"], "direct": ok}
    # Family-level false-discovery rate over the rebuilt leads, from each lead's stored validation p-value.
    p = np.array([((h.evidence or {}).get("validation") or {}).get("p", 1.0) or 1.0 for h in leads], float)
    q = benjamini_hochberg(p) if len(p) else np.array([])
    fdr = [{"family": f["family"], "lead_id": hyps[f["lead"]].id, "p": float(pi), "q": float(qi)} for f, pi, qi in zip(fam["families"], p, q)]
    recorded = len({(h.evidence["family"]["family"]) for h in hyps})
    return {"recorded_families": recorded, "rebuilt_families": len(fam["families"]), "moved": moved, "transitive": transitive,
            "fdr": fdr, "fdr_passed": int(sum(x["q"] <= ctx.cfg.validation_fdr for x in fdr)), "leads": leads,
            "sizes": {f["family"]: f["size"] for f in fam["families"]}, "links": links}


# ---------------------------------------------------------------- regime attribution
TREND_ER = .35   # random walk over ~21 sessions gives about 0.22; 0.35 is a clear directional month


def market_months(ctx: Context) -> pd.DataFrame:
    spot = ctx.spot.dropna()
    spot = spot[spot.index.normalize() >= pd.Timestamp(ctx.disc[0]) - pd.Timedelta(days=10)]
    day_close = spot.groupby(spot.index.normalize()).last()
    days = spot.index.normalize()
    r5 = np.log(spot / spot.shift()).where(days == pd.Series(days, index=spot.index).shift())
    rows = {}
    first = pd.Timestamp(ctx.disc[0]).strftime("%Y-%m")
    for m, dc in day_close.groupby(day_close.index.strftime("%Y-%m")):
        if m < first:
            continue
        prev = day_close[day_close.index < dc.index[0]]
        start = prev.iloc[-1] if len(prev) else spot[spot.index.normalize() == dc.index[0]].iloc[0]
        path = np.r_[start, dc.to_numpy()]
        ret = path[-1] / path[0] - 1
        er = abs(path[-1] - path[0]) / np.abs(np.diff(path)).sum() if np.abs(np.diff(path)).sum() > 0 else 0.0
        rv = float(r5[r5.index.strftime("%Y-%m") == m].std() * math.sqrt(BARS_PER_SESSION * 252))
        rows[m] = {"return": float(ret), "vol": rv, "efficiency": float(er),
                   "kind": ("Trending up" if ret > 0 else "Trending down") if er >= TREND_ER else "Range"}
    return pd.DataFrame(rows).T


def _benchmarks(ctx: Context, h: int, val_only=True):
    """Average forward return of EVERY bar, same horizon: by month (drift) and by 30-minute slot (time of day)."""
    idx = ctx.feats.index
    fwd = pd.Series(forward_returns(ctx.fut, h) * 1e4, index=idx)
    if val_only:
        fwd = fwd[np.isin(idx.normalize().to_numpy(), ctx.val)]
    fwd = fwd.dropna()
    slot = fwd.index.hour * 2 + fwd.index.minute // 30
    return fwd.groupby(fwd.index.strftime("%Y-%m")).mean(), fwd.groupby(slot).mean()


def regimes(ctx: Context, leads: list, tr: dict, fam_rows: list) -> dict:
    mk = market_months(ctx)
    bench, out = {}, []
    for h in leads:
        hz, d = h.spec["horizon"], h.spec["direction"]
        if hz not in bench:
            bench[hz] = _benchmarks(ctx, hz)
        by_month, by_slot = bench[hz]
        v = tr[h.id][tr[h.id].period == "validation"]
        row = {"family": _fam(ctx, h), "lead_id": h.id, "trades": int(len(v))}
        if len(v) >= 5:
            slot = v.entry.dt.hour * 2 + v.entry.dt.minute // 30
            drift = v.gross - d * v.month.map(by_month).fillna(0.0).to_numpy()
            tod = v.gross - d * slot.map(by_slot).fillna(0.0).to_numpy()
            row["gross"], row["gross_t"], _ = _t(v.gross, v.day)
            row["vs_drift"], row["vs_drift_t"], _ = _t(drift, v.day)
            row["vs_time_of_day"], row["vs_time_of_day_t"], _ = _t(tod, v.day)
            row["benchmark_drift"] = float((v.gross - drift).mean())
        t = tr[h.id]
        kinds = t.month.map(mk["kind"])
        row["by_kind"] = {k: {"gross": float(g.gross.mean()), "trades": int(len(g)), "months": int(g.month.nunique())}
                          for k, g in t.assign(kind=kinds.to_numpy()).groupby("kind")}
        out.append(row)
    # Common exposure: monthly family results, raw and after removing the market's return and volatility.
    monthly = pd.DataFrame({r["lead_id"]: {m: x["gross"] for m, x in r["by_month"].items() if x["n"] >= 3} for r in fam_rows})
    X = mk.reindex(monthly.index)[["return", "vol"]].astype(float)
    resid = pd.DataFrame(index=monthly.index)
    expo = []
    for c in monthly.columns:
        y = monthly[c].dropna()
        x = X.loc[y.index]
        if len(y) >= 6:
            A = np.c_[np.ones(len(y)), x.to_numpy()]
            beta, *_ = np.linalg.lstsq(A, y.to_numpy(), rcond=None)
            resid[c] = pd.Series(y.to_numpy() - A @ beta, index=y.index)
            r2 = 1 - (resid[c].dropna() ** 2).sum() / ((y - y.mean()) ** 2).sum() if y.var() > 0 else 0.0
            expo.append({"lead_id": int(c), "months": int(len(y)), "r2": float(r2),
                         "corr_return": float(np.corrcoef(y, x["return"])[0, 1]) if x["return"].std() > 0 else None,
                         "corr_vol": float(np.corrcoef(y, x["vol"])[0, 1]) if x["vol"].std() > 0 else None})
    def mean_corr(df):
        v = []
        for i, a in enumerate(df.columns):
            for b in df.columns[i + 1:]:
                both = df[[a, b]].dropna()
                if len(both) >= 6 and both.std().min() > 0:
                    v.append(float(np.corrcoef(both[a], both[b])[0, 1]))
        return (float(np.mean(v)) if v else None), len(v)
    raw, n = mean_corr(monthly)
    adj, _ = mean_corr(resid)
    good = fam_rows and pd.Series({m: sum(1 for r in fam_rows if r["by_month"].get(m, {}).get("n", 0) >= 3 and r["by_month"][m]["gross"] > 0)
                                   for m in mk.index})
    table = [{"month": m, **{k: (float(x) if k != "kind" else x) for k, x in mk.loc[m].items()},
              "families_positive": int(good.get(m, 0)) if good is not False else 0,
              "families_trading": sum(1 for r in fam_rows if r["by_month"].get(m, {}).get("n", 0) >= 3),
              "period": "validation" if np.datetime64(pd.Timestamp(m + "-01")) >= ctx.val[0].astype("datetime64[M]") else "discovery"}
             for m in mk.index]
    return {"months": table, "leads": out, "exposure": expo, "corr_raw": raw, "corr_adjusted": adj, "pairs": n, "trend_threshold": TREND_ER}


# ---------------------------------------------------------------- statistical power
def power(ctx: Context, leads: list, tr: dict, edge: float, families: int) -> dict:
    """How many more trades each lead would need for an edge of `edge` bps before costs (the
    break-even size at the current cost assumption) to be found with 80% power, under the
    validation design: day-clustered errors, one-sided, the false-discovery level spread over
    every family tested (Benjamini-Hochberg's strictest rank). Uses each lead's own variability."""
    from scipy.stats import norm
    alpha = ctx.cfg.validation_fdr / max(families, 1)
    za, zb = float(norm.isf(alpha)), float(norm.isf(.20))
    rows = []
    for h in leads:
        v = tr[h.id][tr[h.id].period == "validation"]
        n = len(v)
        row = {"family": _fam(ctx, h), "lead_id": h.id, "trades": int(n)}
        if n >= 5:
            m, t, k = _t(v.gross, v.day)
            se = abs(m / t) if t else float(v.gross.std(ddof=1) / math.sqrt(n))
            sd = se * math.sqrt(n)                      # per-trade variability, including same-day clustering
            need = math.ceil(((za + zb) * sd / edge) ** 2) if edge > 0 else None
            rate = n / len(ctx.val)
            more = max(0, need - n) if need else None
            row.update({"sd": float(sd), "detectable": float((za + zb) * se), "needed": need, "more_trades": more,
                        "more_sessions": (math.ceil(more / rate) if more and rate > 0 else 0), "per_session": float(rate),
                        "verdict": ("Already significant at this level" if t is not None and t >= za else
                                    "Enough data: an edge of this size would probably have shown" if need and n >= need
                                    else "Underpowered: validation could not have shown an edge of this size")})
        rows.append(row)
    return {"edge": float(edge), "alpha": alpha, "power": .80, "families": families, "leads": rows}


# ---------------------------------------------------------------- variants, field by field
def variants(ctx: Context, tr: dict, link_rows: dict) -> list:
    """Four separate questions per variant, on validation data:
    standalone: does it earn before costs on all its own trades?
    non-overlapping: does it earn on trades the lead does not take?
    beyond the lead: is its daily result more than a multiple of the lead's (regression intercept)?
    after multiple testing: does that last answer survive the false-discovery correction across all variants?"""
    from scipy.stats import t as tdist
    rows = []
    for fno, ms in ctx.members.items():
        lead = next(m for m in ms if m.id == ctx.leads_by_family[fno])
        L = tr[lead.id][tr[lead.id].period == "validation"]
        for m in ms:
            if m.id == lead.id:
                continue
            V = tr[m.id][tr[m.id].period == "validation"]
            r = {"family": fno, "lead_id": lead.id, "variant_id": m.id, **link_rows.get(m.id, {}), "trades": int(len(V))}
            r["standalone"], r["standalone_t"], _ = _t(V.gross, V.day) if len(V) >= 10 else (None, None, 0)
            own = V[~V.ts.isin(set(L.ts))]
            r["own_trades"] = int(len(own))
            r["own"], r["own_t"], _ = _t(own.gross, own.day) if len(own) >= 10 else (None, None, 0)
            dv, dl = V.groupby("day").gross.sum(), L.groupby("day").gross.sum()
            both = pd.concat([dv, dl], axis=1, sort=True).fillna(0.0)
            r["beyond"] = r["beyond_t"] = r["beyond_p"] = None
            if len(both) >= 20 and both.iloc[:, 1].std() > 0:
                y, x = both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy()
                A = np.c_[np.ones(len(y)), x]
                beta, *_ = np.linalg.lstsq(A, y, rcond=None)
                e = y - A @ beta
                cov = (e @ e) / (len(y) - 2) * np.linalg.inv(A.T @ A)
                r["beyond"], r["beyond_t"] = float(beta[0]), float(beta[0] / math.sqrt(cov[0, 0])) if cov[0, 0] > 0 else None
                r["beta_to_lead"] = float(beta[1])
                if r["beyond_t"] is not None:
                    r["beyond_p"] = float(tdist.sf(r["beyond_t"], len(y) - 2))
            rows.append(r)
    p = np.array([r["beyond_p"] if r["beyond_p"] is not None else 1.0 for r in rows])
    for r, q in zip(rows, benjamini_hochberg(p) if len(p) else []):
        r["beyond_q"] = float(q)
        if q <= ctx.cfg.validation_fdr:
            r["verdict"] = "Distinct: earns beyond its lead after the false-discovery correction"
        elif r["beyond_t"] is not None and r["beyond_t"] > Z:
            r["verdict"] = "Some sign of its own, not significant after correcting for all variants"
        elif r["standalone_t"] is not None and r["standalone_t"] > Z:
            r["verdict"] = "Earns alone, but its lead explains it"
        else:
            r["verdict"] = "Adds nothing beyond the lead"
    return rows



# ---------------------------------------------------------------- 5. data coverage
def coverage(ctx: Context, specs: list) -> dict:
    fut = ctx.fut
    days = fut.index.normalize()
    per_day = pd.Series(1, index=fut.index).groupby(days).sum()
    short = per_day[per_day < BARS_PER_SESSION]
    gaps = []
    for d, g in fut.groupby(days):
        step = g.index.to_series().diff().dt.total_seconds().div(300).iloc[1:]
        if (step > 1).any():
            gaps.append({"day": str(d.date()), "missing": int((step - 1)[step > 1].sum()), "bars": int(len(g))})
    spot_missing = int(fut.spot.isna().sum())
    peer_days = set(ctx.peer.index.normalize()) if len(ctx.peer) else set()
    peer_missing = sorted(str(d.date()) for d in per_day.index if d not in peer_days)
    exp = fut.expiry.groupby(days).last()
    rolls = [str(d.date()) for d, e, p in zip(exp.index[1:], exp.to_numpy()[1:], exp.to_numpy()[:-1]) if e != p]
    r = np.log(fut.close / fut.close.shift()).where(days == pd.Series(days, index=fut.index).shift())
    sd = r.rolling(BARS_PER_SESSION * 5, min_periods=BARS_PER_SESSION).std()
    outliers = fut.index[(r.abs() > 8 * sd).to_numpy()]
    zero_vol = int((fut.volume.fillna(0) <= 0).sum()) if "volume" in fut else 0
    # A jump the index itself also made is a real market move; one only in the futures is a suspect print.
    spot_r = np.log(fut.spot / fut.spot.shift()).where(days == pd.Series(days, index=fut.index).shift())
    detail = []
    for t in outliers[:20]:
        fr, sr = float(r.loc[t] * 1e4), float(spot_r.loc[t] * 1e4) if pd.notna(spot_r.loc[t]) else None
        real = sr is not None and np.sign(sr) == np.sign(fr) and abs(sr) >= .5 * abs(fr)
        detail.append({"ts": str(t), "futures_bps": fr, "spot_bps": sr, "sd_bps": float(sd.loc[t] * 1e4),
                       "verdict": "The index moved too: a real market move" if real else "Futures only: check this bar"})
    lost = []
    for h in specs:
        idx = ctx.feats.index
        rule = freeze(h.spec, ctx.feats[np.isin(idx.normalize().to_numpy(), ctx.disc)])
        m = mask(rule, ctx.feats)
        fwd = forward_returns(fut, h.spec["horizon"])
        late = np.zeros(len(idx), bool)        # signals that cannot finish before the close are expected losses, not data problems
        bar_no = pd.Series(1, index=idx).groupby(idx.normalize()).cumcount().to_numpy()
        late[bar_no + 1 + h.spec["horizon"] >= per_day.reindex(idx.normalize()).to_numpy()] = True
        lost.append(int((m & np.isnan(fwd) & ~late).sum()))
    return {"sessions": int(len(per_day)), "full_sessions": int((per_day >= BARS_PER_SESSION).sum()),
            "short_sessions": [{"day": str(d.date()), "bars": int(n), "special": bool(n < 30)} for d, n in short.items()][:40], "short_count": int(len(short)),
            "jumps": detail,
            "gap_days": gaps[:40], "gap_count": len(gaps), "missing_bars": int(sum(g["missing"] for g in gaps) + (BARS_PER_SESSION - short).clip(lower=0).sum()),
            "spot_missing_bars": spot_missing, "peer_missing_days": peer_missing[:40], "peer_missing_count": len(peer_missing),
            "rolls": rolls, "outliers": [str(t) for t in outliers[:20]], "outlier_count": int(len(outliers)), "zero_volume_bars": zero_vol,
            "signals_lost_to_gaps": int(sum(lost)), "signals_checked": len(specs)}


def run(session, job_id: int) -> dict:
    ctx = load(session, job_id)
    hyps = [h for h in ctx.hyps if (h.evidence or {}).get("family")]
    if not hyps:
        raise ValueError("This job predates hypothesis families. Run a new discovery job first.")
    tr = {h.id: trades(ctx, h.spec) for h in hyps}
    audit = dedup(ctx, tr)                          # the families as the job recorded them
    fam = refamily(ctx, hyps, tr)                   # rebuilt with the corrected rule; used from here on
    leads = sorted(fam.pop("leads"), key=lambda h: _fam(ctx, h))
    per = family_periods(ctx, leads, tr)
    cst = cost_audit(ctx, leads, tr)
    stab = [stability(ctx, h, tr[h.id]) for h in hyps]
    tally = {}
    for x in stab:
        tally[x["verdict"]] = tally.get(x["verdict"], 0) + 1
    var = variants(ctx, tr, fam.pop("links"))
    distinct = sum(r["verdict"].startswith("Distinct") for r in var)
    assumed = next(c["cost"] for c in cst["cases"] if c["case"] == "Current assumption")
    out = {"job": job_id, "symbol": ctx.job.symbol, "created": now_ist().isoformat(),
           "periods": {"discovery": [str(ctx.disc[0])[:10], str(ctx.disc[-1])[:10]], "validation": [str(ctx.val[0])[:10], str(ctx.val[-1])[:10]]},
           "rebuild": fam, "families": per, "regimes": regimes(ctx, leads, tr, per["families"]), "costs": cst,
           "power": power(ctx, leads, tr, assumed, len(leads)), "stability": {"candidates": stab, "summary": tally},
           "dedup": {**audit, "variants": var, "distinct": distinct, "duplicates": len(var) - distinct,
                     "independent_ideas": fam["rebuilt_families"] + distinct},
           "coverage": coverage(ctx, leads)}
    out["headline"] = headline(out)
    return out


def headline(d: dict) -> list[str]:
    f, c, s, u, v, b = d["families"]["families"], d["costs"], d["stability"]["summary"], d["dedup"], d["coverage"], d["rebuild"]
    g, pw = d["regimes"], d["power"]["leads"]
    lines = []
    if b["moved"]:
        lines.append(f"Families rebuilt with the corrected similarity rule: {b['rebuilt_families']} (the job recorded {b['recorded_families']}); "
                     f"{len(b['moved'])} candidates changed family. Everything below uses the rebuilt families.")
    rep = sum(x["verdict"] == "Repeatable before costs" for x in f)
    lines.append(f"{rep} of {len(f)} families earn before costs repeatedly on validation data; {b['fdr_passed']} pass the family-level false-discovery test.")
    if c["average_gross"] is not None:
        lines.append(f"Family leads average {c['average_gross']:+.1f} bps before any cost on validation data"
                     + (", so costs are not what decides it." if c["average_gross"] <= 0 else
                        f"; {next(x['leads_positive'] for x in c['cases'])} of {len(c['leads'])} would be positive even with no spread at all."))
    if g["corr_raw"] is not None and g["corr_adjusted"] is not None:
        lines.append(f"Families' monthly results correlate {g['corr_raw']:+.2f}; after removing the market's monthly return and volatility, {g['corr_adjusted']:+.2f}.")
    under = [r for r in pw if r.get("needed") and r["trades"] < r["needed"]]
    if pw:
        lines.append(f"{len(under)} of {len(pw)} leads had too few validation trades to show a break-even edge of {d['power']['edge']:.1f} bps.")
    if s:
        top = max(s, key=s.get)
        lines.append(f"Most common stability finding: {top.lower()} ({s[top]} of {sum(s.values())}).")
    lines.append(f"{u['distinct']} of {u['distinct'] + u['duplicates']} variants earn beyond their lead after the false-discovery correction.")
    lines.append(f"{v['full_sessions']} of {v['sessions']} sessions are complete; {v['signals_lost_to_gaps']} lead signals were lost to missing bars.")
    return lines


def format_report(d: dict) -> str:
    fx = lambda x, n=1: "  n/a" if x is None else f"{x:+.{n}f}"
    pc = lambda x: "  n/a" if x is None else f"{x:.0%}"
    L = [f"Research diagnosis, job {d['job']} ({d['symbol']}). Discovery {d['periods']['discovery'][0]} to {d['periods']['discovery'][1]}, "
         f"validation {d['periods']['validation'][0]} to {d['periods']['validation'][1]}. The holdout was not opened.", ""]
    L += [f"  {x}" for x in d["headline"]]

    b, u = d["rebuild"], d["dedup"]
    L += ["", "1. Families: the job's record, then rebuilt with the corrected rule"]
    for x in u["checks"]:
        L.append(f"  {'PASS' if x['passed'] else 'FAIL'}  {x['check']}" + (f": {x['detail']}" if x["detail"] else ""))
    L.append(f"  Rebuilt: {b['rebuilt_families']} families (recorded {b['recorded_families']}). Every member is directly similar to its lead.")
    for m in b["moved"][:20]:
        L.append(f"    #{m['id']}: recorded under lead #{m['recorded_lead']}, now " + ("leads its own family" if m["rebuilt_lead"] == m["id"] else f"under lead #{m['rebuilt_lead']}"))
    if b["transitive"]:
        L.append(f"  Similar only through a variant, not to the lead (kept apart): " +
                 ", ".join(f"#{x['id']} to family {x['family']} via {', '.join('#' + str(i) for i in x['via'])}" for x in b["transitive"][:10]))
    low = min(b["fdr"], key=lambda x: x["q"]) if b["fdr"] else None
    if low:
        L.append(f"  Family-level false-discovery test over {len(b['fdr'])} leads: {b['fdr_passed']} pass; lowest q {low['q']:.2f} (family {low['family']}).")

    f = d["families"]
    L += ["", "2. Family periods (before costs; validation unless marked)",
          f"  {'Fam':>3} {'Lead':>5} {'Trades':>7} {'Gross':>7} {'t':>6} {'Months +':>9} {'Top 2':>6}  Verdict"]
    for r in f["families"]:
        L.append(f"  {r['family']:>3} #{r['lead_id']:<4} {r['validation_trades']:>7} {fx(r['validation_gross']):>7} {fx(r['validation_t']):>6} "
                 f"{pc(r['months_positive']):>6} of {r['months_judged']:<2} {pc(r['top2_share']):>5}  {r['verdict']}")
    L.append("  Months +: share of validation months (5+ trades) with positive gross. Top 2: share of all before-cost profit, in- and out-of-sample, from the best two months.")

    g = d["regimes"]
    L += ["", "3. Regime attribution",
          f"  {'Month':<8} {'Return':>7} {'Vol':>6} {'Kind':<14} {'Families +':>11}"]
    for m in g["months"]:
        L.append(f"  {m['month']:<8} {m['return']:>+7.1%} {m['vol']:>6.0%} {m['kind']:<14} {m['families_positive']:>4} of {m['families_trading']:<4}"
                 + ("" if m["period"] == "validation" else "  (discovery)"))
    L.append(f"  Kind: trending when the month's net move is at least {g['trend_threshold']:.0%} of the distance travelled day to day; otherwise range.")
    if g["corr_raw"] is not None:
        L.append(f"  Families' monthly results correlate {g['corr_raw']:+.2f} on average over {g['pairs']} pairs; "
                 f"after removing each month's market return and volatility, {fx(g['corr_adjusted'], 2)}.")
    L += ["", f"  {'Fam':>3} {'Gross':>7} {'t':>5} {'vs drift':>9} {'t':>5} {'vs time of day':>15} {'t':>5}   Gross by month kind (all periods)"]
    for r in g["leads"]:
        kinds = "; ".join(f"{k} {x['gross']:+.1f} ({x['trades']})" for k, x in sorted(r["by_kind"].items()))
        L.append(f"  {r['family']:>3} {fx(r.get('gross')):>7} {fx(r.get('gross_t')):>5} {fx(r.get('vs_drift')):>9} {fx(r.get('vs_drift_t')):>5} "
                 f"{fx(r.get('vs_time_of_day')):>15} {fx(r.get('vs_time_of_day_t')):>5}   {kinds}")
    L.append("  vs drift: each trade less the average same-direction return of every bar that month. vs time of day: less that of every bar in the same half hour.")

    c = d["costs"]
    L += ["", "4. Cost audit (family leads, validation trades, bps of notional)",
          f"  {'Fam':>3} {'Trades':>7} {'Gross':>7} {'Fixed':>6} {'Entry':>6} {'Exit':>6} {'Flipped':>8} {'Open 30m':>9}"]
    for r in c["leads"]:
        L.append(f"  {r['family']:>3} {r['trades']:>7} {fx(r['gross']):>7} {r['fixed']:>6.2f} {r['entry_half']:>6.2f} {r['exit_half']:>6.2f} "
                 f"{pc(r['flipped_by_cost']):>8} {pc(r['entries_first_30m']):>9}")
    L += ["", f"    {'Cost sensitivity':<29}{'Cost':>5} {'Avg net':>8} {'Leads positive':>16}"]
    for x in c["cases"]:
        L.append(f"    {x['case']:<29}{'  n/a' if x['cost'] is None else format(x['cost'], '5.2f')} {fx(x['average_net']):>8} "
                 f"{'' if x['leads_positive'] is None else str(x['leads_positive']) + ' of ' + str(len(c['leads'])):>16}   {x['note']}")
    L.append("  The lowest case is a sensitivity check. It is not evidence that a strategy is viable.")

    p = d["power"]
    L += ["", f"5. Statistical power: trades needed to show a {p['edge']:.1f} bps edge before costs (break-even at the current cost assumption)",
          f"  80% power, one-sided at {p['alpha']:.4f} (the false-discovery level over {p['families']} families), each lead's own variability, same-day trades clustered.",
          f"  {'Fam':>3} {'Trades':>7} {'Std dev':>7} {'Detectable':>11} {'Needed':>7} {'More':>6} {'Sessions':>9}  Verdict"]
    for r in p["leads"]:
        if "needed" not in r:
            L.append(f"  {r['family']:>3} {r['trades']:>7}   too few trades to estimate")
            continue
        L.append(f"  {r['family']:>3} {r['trades']:>7} {r['sd']:>7.1f} {r['detectable']:>11.1f} {r['needed']:>7} {r['more_trades']:>6} {r['more_sessions']:>9}  {r['verdict']}")
    L.append("  Std dev: bps per trade. Detectable: the smallest edge the existing trades could show. Sessions: further sessions at the lead's own signal rate.\n"
             "  Those further trades must come from data no research has used, not from the holdout.")

    s = d["stability"]
    L += ["", "6. Stability (validation in five blocks, as walk-forward uses)"]
    for k, n in sorted(s["summary"].items(), key=lambda kv: -kv[1]):
        L.append(f"  {k:<32}{n:>4}")

    L += ["", "7. Variants against their lead (validation, before costs)",
          f"  {'Fam':>3} {'Var':>5} {'Lead':>5} {'Alone':>7} {'t':>5} {'Own trades':>11} {'t':>5} {'Beyond lead':>12} {'t':>5} {'q':>5}  Verdict"]
    for r in u["variants"]:
        L.append(f"  {r['family']:>3} #{r['variant_id']:<4} #{r['lead_id']:<4} {fx(r['standalone']):>7} {fx(r['standalone_t']):>5} "
                 f"{fx(r['own']):>6} ({r['own_trades']:>2}) {fx(r['own_t']):>5} {fx(r['beyond']):>12} {fx(r['beyond_t']):>5} "
                 f"{'  n/a' if r.get('beyond_q') is None else format(r['beyond_q'], '5.2f')}  {r['verdict']}")
    L.append("  Alone: all its trades. Own trades: those the lead does not take. Beyond lead: its daily result not explained by the lead's.\n"
             f"  q: false-discovery rate for 'beyond lead' across all {len(u['variants'])} variants. Independent ideas: {u['independent_ideas']}.")

    v = d["coverage"]
    L += ["", "8. Data coverage (futures bars, discovery and validation)",
          f"  Sessions {v['sessions']}, complete {v['full_sessions']}, short {v['short_count']}, with gaps inside {v['gap_count']}; "
          f"about {v['missing_bars']:,} bars missing.",
          f"  Spot missing on {v['spot_missing_bars']:,} bars; related index missing on {v['peer_missing_count']} days; "
          f"{v['zero_volume_bars']:,} bars with no volume; {v['outlier_count']} price jumps over 8 standard deviations.",
          f"  Contract rolls: {len(v['rolls'])}. No trade spans a roll or a session boundary.",
          f"  Lead signals that could not be traded because of missing bars: {v['signals_lost_to_gaps']}."]
    for x in v["short_sessions"][:12]:
        L.append(f"  Short session {x['day']}: {x['bars']} bars" + (" — a special session (such as Muhurat trading), not missing data" if x["special"] else ""))
    for j in v.get("jumps", [])[:8]:
        L.append(f"  Jump {j['ts']}: futures {j['futures_bps']:+.0f} bps, index {fx(j['spot_bps'], 0)} bps (typical bar {j['sd_bps']:.0f}). {j['verdict']}.")
    return "\n".join(L)

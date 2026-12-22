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
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sqlalchemy import select

from . import costs
from .config import BARS_PER_SESSION, PEER, ResearchConfig
from .data.store import load_dataset
from .db import Hypothesis, Job, now_ist
from .execution import CostModel, bucket_label, bucket, vol_regime
from .features.engine import compute
from .research import _ts
from .strategy.rules import forward_returns, freeze, mask, take_trades
from .validation import similarity
from .validation.stats import daily_t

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
        rows.append({"family": h.evidence["family"]["family"], "lead_id": h.id, "title": h.title, "verdict": verdict,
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
        rows.append({"family": h.evidence["family"]["family"], "lead_id": h.id, "trades": int(len(v)), "gross": float(v.gross.mean()),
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
        for m in ms:
            if m.id == lead:
                continue
            L = link(lead, m.id)
            if not L["linked"]:
                bad_variant.append(m.id)
            # Does the variant add anything? Its trades that the lead does not take, before costs.
            own = disc[m.id][~disc[m.id].ts.isin(set(disc[lead].ts))]
            vown = tr[m.id][(tr[m.id].period == "validation") & ~tr[m.id].ts.isin(set(tr[lead].ts))]
            mo, to, _ = _t(own.gross, own.day) if len(own) >= 10 else (None, None, 0)
            mv, tv, _ = _t(vown.gross, vown.day) if len(vown) >= 20 else (None, None, 0)
            # Judged out of sample only: every shortlisted candidate looks good on discovery data by construction.
            distinct = tv is not None and tv > Z
            rows.append({"family": k, "lead_id": lead, "variant_id": m.id, **{x: L[x] for x in ("conditions", "overlap", "correlation")},
                         "own_trades": int(len(own)), "own_trades_validation": int(len(vown)), "own_gross_discovery": mo, "own_gross_validation": mv,
                         "own_t_validation": tv, "verdict": "Distinct: earns on its own trades out of sample" if distinct else "Adds nothing beyond the lead"})
    singles = [ms[0] for ms in fams.values() if len(ms) == 1]
    for s in singles:
        for l in leads_all:
            if l.id != s.id and l.discovery["t"] >= s.discovery["t"] and link(l.id, s.id)["linked"]:
                bad_single.append(s.id)
                break
    ok("Every variant is directly similar to its lead", not bad_variant, f"Not similar: {bad_variant}" if bad_variant else "")
    ok("No stand-alone idea should have joined a stronger lead", not bad_single, f"Should have joined: {bad_single}" if bad_single else "")
    dup = sum(not r["verdict"].startswith("Distinct") for r in rows)
    return {"checks": checks, "variants": rows, "duplicates": dup, "distinct": len(rows) - dup,
            "independent_ideas": len(fams) + (len(rows) - dup)}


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
            "short_sessions": [{"day": str(d.date()), "bars": int(n)} for d, n in short.items()][:40], "short_count": int(len(short)),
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
    leads = sorted([h for h in hyps if h.evidence["family"]["lead"]], key=lambda h: h.evidence["family"]["family"])
    fam = family_periods(ctx, leads, tr)
    stab = [stability(ctx, h, tr[h.id]) for h in hyps]
    tally = {}
    for s in stab:
        tally[s["verdict"]] = tally.get(s["verdict"], 0) + 1
    out = {"job": job_id, "symbol": ctx.job.symbol, "created": now_ist().isoformat(),
           "periods": {"discovery": [str(ctx.disc[0])[:10], str(ctx.disc[-1])[:10]], "validation": [str(ctx.val[0])[:10], str(ctx.val[-1])[:10]]},
           "families": fam, "costs": cost_audit(ctx, leads, tr), "stability": {"candidates": stab, "summary": tally},
           "dedup": dedup(ctx, tr), "coverage": coverage(ctx, leads)}
    out["headline"] = headline(out)
    return out


def headline(d: dict) -> list[str]:
    f, c, s, u, v = d["families"]["families"], d["costs"], d["stability"]["summary"], d["dedup"], d["coverage"]
    rep = sum(x["verdict"] == "Repeatable before costs" for x in f)
    lines = [f"{rep} of {len(f)} families earn before costs repeatedly on validation data."]
    if c["average_gross"] is not None:
        lines.append(f"Family leads average {c['average_gross']:+.1f} bps before any cost on validation data"
                     + (", so costs are not what decides it." if c["average_gross"] <= 0 else
                        f"; {next(x['leads_positive'] for x in c['cases'])} of {len(c['leads'])} would be positive even with no spread at all."))
    if s:
        top = max(s, key=s.get)
        lines.append(f"Most common stability finding: {top.lower()} ({s[top]} of {sum(s.values())}).")
    lines.append(f"{u['duplicates']} of {u['duplicates'] + u['distinct']} variants add nothing beyond their lead; "
                 f"{'all family checks pass' if all(x['passed'] for x in u['checks']) else 'some family checks FAIL'}.")
    lines.append(f"{v['full_sessions']} of {v['sessions']} sessions are complete; {v['signals_lost_to_gaps']} lead signals were lost to missing bars.")
    return lines


def format_report(d: dict) -> str:
    fx = lambda x, n=1: "  n/a" if x is None else f"{x:+.{n}f}"
    pc = lambda x: "  n/a" if x is None else f"{x:.0%}"
    L = [f"Research diagnosis, job {d['job']} ({d['symbol']}). Discovery {d['periods']['discovery'][0]} to {d['periods']['discovery'][1]}, "
         f"validation {d['periods']['validation'][0]} to {d['periods']['validation'][1]}. The holdout was not opened.", ""]
    L += [f"  {x}" for x in d["headline"]]
    f = d["families"]
    L += ["", "1. Family periods (before costs; validation unless marked)",
          f"  {'Fam':>3} {'Lead':>5} {'Trades':>7} {'Gross':>7} {'t':>6} {'Months +':>9} {'Top 2':>6}  Verdict"]
    for r in f["families"]:
        L.append(f"  {r['family']:>3} #{r['lead_id']:<4} {r['validation_trades']:>7} {fx(r['validation_gross']):>7} {fx(r['validation_t']):>6} "
                 f"{pc(r['months_positive']):>6} of {r['months_judged']:<2} {pc(r['top2_share']):>5}  {r['verdict']}")
    L.append("  Months +: share of validation months (5+ trades) with positive gross. Top 2: share of all before-cost profit, in- and out-of-sample, from the best two months.")
    if f["mean_correlation"] is not None:
        L.append(f"  Same episodes? Average correlation of monthly results between families: {f['mean_correlation']:+.2f} over {f['pairs']} pairs.")
    busy = sorted(f["families_positive_by_month"].items(), key=lambda kv: -kv[1])[:5]
    if busy:
        L.append("  Months in which most families made money before costs: " + ", ".join(f"{m} ({n})" for m, n in busy))
    c = d["costs"]
    L += ["", "2. Cost audit (family leads, validation trades, bps of notional)",
          f"  {'Fam':>3} {'Trades':>7} {'Gross':>7} {'Fixed':>6} {'Entry':>6} {'Exit':>6} {'Flipped':>8} {'Open 30m':>9}"]
    for r in c["leads"]:
        L.append(f"  {r['family']:>3} {r['trades']:>7} {fx(r['gross']):>7} {r['fixed']:>6.2f} {r['entry_half']:>6.2f} {r['exit_half']:>6.2f} "
                 f"{pc(r['flipped_by_cost']):>8} {pc(r['entries_first_30m']):>9}")
    L.append("  Entry, Exit: spread and impact per side. Flipped: trades positive before costs, negative after.")
    L += ["", "  Cost sensitivity           Cost  Avg net   Leads positive"]
    for x in c["cases"]:
        L.append(f"    {x['case']:<26}{'  n/a' if x['cost'] is None else format(x['cost'], '5.2f')} {fx(x['average_net']):>8} "
                 f"{'' if x['leads_positive'] is None else str(x['leads_positive']) + ' of ' + str(len(c['leads'])):>16}   {x['note']}")
    L.append("  The lowest case is a sensitivity check. It is not evidence that a strategy is viable.")
    s = d["stability"]
    L += ["", "3. Stability (validation in five blocks, as walk-forward uses)"]
    for k, n in sorted(s["summary"].items(), key=lambda kv: -kv[1]):
        L.append(f"  {k:<32}{n:>4}")
    L.append("  Changing expectancy: block averages differ by more than their noise (Cochran's Q, p < 0.10).\n"
             "  Too imprecise: stable, but the 90% range of the average is wider than the cost of a trade.")
    u = d["dedup"]
    L += ["", "4. Family deduplication audit"]
    for x in u["checks"]:
        L.append(f"  {'PASS' if x['passed'] else 'FAIL'}  {x['check']}" + (f": {x['detail']}" if x["detail"] else ""))
    L.append(f"  Variants: {u['duplicates']} add nothing beyond their lead, {u['distinct']} earn significantly on trades of their own out of sample. "
             f"Independent ideas, counting distinct variants: {u['independent_ideas']}.")
    for r in u["variants"][:15]:
        L.append(f"    Family {r['family']}: #{r['variant_id']} vs lead #{r['lead_id']}: conditions {r['conditions']:.0%}, entries {r['overlap']:.0%}, "
                 f"results {r['correlation']:+.2f}; on trades of its own, gross {fx(r['own_gross_discovery'])} in discovery, {fx(r['own_gross_validation'])} "
                 f"over {r['own_trades_validation']} validation trades. {r['verdict']}")
    v = d["coverage"]
    L += ["", "5. Data coverage (futures bars, discovery and validation)",
          f"  Sessions {v['sessions']}, complete {v['full_sessions']}, short {v['short_count']}, with gaps inside {v['gap_count']}; "
          f"about {v['missing_bars']:,} bars missing.",
          f"  Spot missing on {v['spot_missing_bars']:,} bars; related index missing on {v['peer_missing_count']} days; "
          f"{v['zero_volume_bars']:,} bars with no volume; {v['outlier_count']} price jumps over 8 standard deviations.",
          f"  Contract rolls: {len(v['rolls'])}. No trade spans a roll or a session boundary.",
          f"  Lead signals that could not be traded because of missing bars: {v['signals_lost_to_gaps']}."]
    if v["short_sessions"]:
        L.append("  Short sessions: " + ", ".join(f"{x['day']} ({x['bars']})" for x in v["short_sessions"][:12]) + (" ..." if v["short_count"] > 12 else ""))
    if v["outliers"]:
        L.append("  Largest jumps at: " + ", ".join(v["outliers"][:8]))
    return "\n".join(L)

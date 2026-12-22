"""Alpha failure analysis: why each rejected hypothesis was rejected, and how sure we can be.

Works only from the evidence a job already stored, so it can be run on any past job.
All figures are per trade, in basis points of futures notional, from walk-forward validation.

For every hypothesis it answers six questions:
  1. Did it fail, and at which gate?
  2. What, in plain words, was the main cause?
  3. Was the sample too small, or was the result unstable from one period to the next?
  4. Did the profit come from a single market regime?
  5. Was it profitable before costs but not after?
  6. Is the failure conclusive (it really loses) or merely inconclusive (too little evidence either way)?
"""
from __future__ import annotations

import math

Z = 1.645                       # one-sided 95%, the same bar the validation gates use
MIN_JUDGE = 10                  # fewer trades than this: nothing can be said

CAUSES = {
    "data": "Data problem",
    "luck": "Likely luck",
    "too_few": "Too few trades",
    "costs": "Real before costs, not after",
    "unstable": "Unstable expectancy",
    "no_edge": "No edge on fresh data",
    "fragile": "Fragile to execution",
    "regime": "One market regime only",
    "month": "One lucky month",
    "holdout": "Failed the final holdout",
    "variant": "Variant of a stronger hypothesis",
    "drift": "Mostly market drift",
    "reused": "Holdout already used for it",
}
VERDICTS = {
    "against": "Conclusively unprofitable",
    "inconclusive": "Inconclusive",
    "edge_but_rejected": "Profitable, but rejected on robustness",
    "no_data": "Not enough data to judge",
}


def _num(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def _se(v: dict) -> float | None:
    """Standard error of the mean per trade, recovered from the stored mean and clustered t."""
    net, t = _num(v.get("net")), _num(v.get("t"))
    if net is None or not t:
        return None
    return abs(net / t)


POWER_Z = Z + 0.84             # one-sided 5% test with 80% power


def sample_and_stability(ev: dict, min_trades: int, cost: float | None = None, sessions: int | None = None) -> dict:
    v = ev.get("validation") or {}
    folds = [f for f in (ev.get("wf_folds") or []) + (ev.get("cv_folds") or []) if f.get("trades")]
    nets = [f["net"] for f in folds if f.get("net") is not None]
    out = {"trades": int(v.get("trades") or 0), "min_trades": min_trades, "folds": len(nets),
           "folds_profitable": sum(n > 0 for n in nets)}
    out["fold_win_share"] = out["folds_profitable"] / len(nets) if nets else None
    if len(nets) >= 3:
        mean = sum(nets) / len(nets)
        sd = math.sqrt(sum((n - mean) ** 2 for n in nets) / (len(nets) - 1))
        out["fold_mean"], out["fold_spread"] = mean, sd
        # Unstable: the sign changes from period to period and the spread swamps the average.
        out["unstable"] = bool(0.25 <= out["fold_win_share"] <= 0.75 and sd > abs(mean))
    else:
        out["fold_mean"] = out["fold_spread"] = None
        out["unstable"] = False
    out["too_few"] = out["trades"] < min_trades
    # How many trades the same average would need to be significant, if it held up.
    net, se = _num(v.get("net")), _se(v)
    gross = _num(v.get("gross"))
    out["trades_needed"] = out["sessions_needed"] = out["mde"] = None
    out["trades_per_session"] = out["trades"] / sessions if sessions else None
    if se and out["trades"]:
        sd_trade = se * math.sqrt(out["trades"])
        # Smallest after-cost edge this many trades could detect 80% of the time.
        out["mde"] = POWER_Z * se
        if net and net > 0:
            out["trades_needed"] = int(math.ceil((Z * sd_trade / net) ** 2))
            if out["trades_per_session"]:
                out["sessions_needed"] = int(math.ceil(out["trades_needed"] / out["trades_per_session"]))
    # Underpowered: even an edge as large as the whole cost could not be reliably detected.
    out["underpowered"] = bool(out["too_few"] or (out["mde"] is not None and cost and out["mde"] > cost))
    out["evidence"] = ("too_few" if out["too_few"] else "underpowered" if out["underpowered"] else "adequate")
    return out


def regime_concentration(ev: dict, min_regime_trades: int, cost: float | None) -> dict:
    """Where the move came from, before costs: a pattern that only works in one kind of market
    is a regime bet, whatever its overall average says."""
    rows = [r for r in ev.get("regimes") or [] if r.get("trades")]
    c = cost or 0.0
    total = [(r["regime"], (r["net"] + c) * r["trades"], r["trades"]) for r in rows if r.get("net") is not None]
    gains = [(name, p, n) for name, p, n in total if p > 0]
    gain_sum = sum(p for _, p, _ in gains)
    best = max(gains, key=lambda x: x[1]) if gains else None
    judged = [r for r in rows if r["trades"] >= min_regime_trades]
    out = {"regimes": len(rows), "judged": len(judged), "profitable": sum(r["net"] > 0 for r in judged),
           "best": best[0] if best else None, "best_share": best[1] / gain_sum if best and gain_sum > 0 else None}
    overall = sum(p for _, p, _ in total)
    out["concentrated"] = bool(overall > 0 and out["best_share"] is not None and len(rows) >= 2 and out["best_share"] >= .70)
    months = [m["net"] for m in ev.get("months") or []]
    pos = sum(m for m in months if m > 0)
    out["best_month_share"] = max(months) / pos if months and pos > 0 else None
    return out


def cost_effect(ev: dict, disc: dict, cost_bps: float | None) -> dict:
    v = ev.get("validation") or {}
    gross, net, se = _num(v.get("gross")), _num(v.get("net")), _se(v)
    out = {"gross": gross, "net": net, "cost": (gross - net) if gross is not None and net is not None else cost_bps,
           "discovery_gross": _num(disc.get("gross")), "discovery_net": _num(disc.get("net"))}
    out["gross_t"] = gross / se if gross is not None and se else None
    out["net_t"] = _num(v.get("t"))
    # Costs are the cause when the move is real (significant) before costs and gone after.
    out["real_before_costs"] = bool(out["gross_t"] is not None and out["gross_t"] > Z)
    out["profitable_before_costs"] = bool(gross is not None and gross > 0)
    out["costs_killed_it"] = bool(out["profitable_before_costs"] and (net is None or net <= 0))
    out["cost_share_of_move"] = out["cost"] / gross if gross and gross > 0 and out["cost"] is not None else None
    return out


def drift(ev: dict) -> dict:
    """How much of the before-cost result simply holding in the same direction would also have made."""
    b, v = ev.get("baseline") or {}, ev.get("validation") or {}
    gross, base = _num(v.get("gross")), _num(b.get("gross"))
    out = {"baseline": base, "baseline_t": _num(b.get("t")), "excess": _num(b.get("excess"))}
    out["share"] = base / gross if gross and gross > 0 and base is not None else None
    out["mostly_drift"] = bool(gross is not None and gross > 0 and base is not None and base > 0 and (out["excess"] or 0) <= .5 * gross)
    return out


EDGE = {
    "economic": "Economic edge",
    "uneconomic": "Real edge, uneconomic after costs",
    "drift": "Only market drift",
    "none": "No underlying edge shown",
    "unknown": "Too little data",
}


def edge_type(ev: dict) -> dict:
    """Gross and net judged separately, on fresh data.

    economic:   the after-cost result is profitable across its whole 90% range;
    uneconomic: before costs it beats simply holding, significantly, but it does not pay after costs;
    drift:      positive before costs, but no better than holding;
    none:       not even the before-cost result is distinguishable from zero.
    """
    v, b = ev.get("validation") or {}, ev.get("baseline") or {}
    n = int(v.get("trades") or 0)
    gross, net = _num(v.get("gross")), _num(v.get("net"))
    gt = _num(v.get("gross_t"))
    if gt is None and gross is not None and _se(v):
        gt = gross / _se(v)                     # older jobs: same standard error, cost is a constant shift
    et = _num(b.get("excess_t"))
    if et is None and _num(b.get("excess")) is not None and gt and gross:
        et = _num(b.get("excess")) / abs(gross / gt)
    low = _num((v.get("interval") or {}).get("low"))
    if n < MIN_JUDGE or gross is None:
        key = "unknown"
    elif low is not None and low > 0:
        key = "economic"
    elif (et is not None and et > Z) or (et is None and gt is not None and gt > Z):
        # Without a hold-only comparison (older jobs), significant before costs is the best available test.
        key = "uneconomic"
    elif gt is not None and gt > Z:
        key = "drift"
    else:
        key = "none"
    gi = v.get("gross_interval") or {}
    return {"key": key, "label": EDGE[key], "gross": gross, "gross_t": gt, "gross_low": _num(gi.get("low")), "gross_high": _num(gi.get("high")),
            "net": net, "net_t": _num(v.get("t")), "net_low": low, "net_high": _num((v.get("interval") or {}).get("high")),
            "excess": _num(b.get("excess")), "excess_t": et, "cost": _num(v.get("cost")) or ((gross - net) if gross is not None and net is not None else None)}


INCONCLUSIVE = {
    "insufficient_trades": "Insufficient trades",
    "weak_power": "Weak statistical power",
    "unstable": "Unstable across periods",
    "small_effect": "Effect smaller than detectable",
}


def why_inconclusive(s: dict, v: dict, cost: float | None, observed: float | None = None) -> dict | None:
    """For a result that neither clearly pays nor clearly loses: every reason that applies, most basic first."""
    if v["key"] not in ("inconclusive", "no_data"):
        return None
    reasons = []
    if s["too_few"] or s["trades"] < MIN_JUDGE:
        reasons.append("insufficient_trades")
    if s["mde"] is not None and cost and s["mde"] > cost:
        reasons.append("weak_power")
    if s["unstable"]:
        reasons.append("unstable")
    if not reasons:
        reasons.append("small_effect")
    detail = {
        "insufficient_trades": f"{s['trades']} trades on fresh data; at least {s['min_trades']} are needed.",
        "weak_power": f"The smallest edge {s['trades']} trades could reliably detect is {s['mde']:.1f} bps, more than the {cost:.1f} bps cost of a trade."
                      if s["mde"] is not None and cost else "",
        "unstable": f"Profitable in {s['folds_profitable']} of {s['folds']} test periods; results swing between profit and loss.",
        "small_effect": (f"Enough trades and stable, but the observed {observed:+.1f} bps after costs is below the {s['mde']:.1f} bps this sample can reliably detect."
                         if observed is not None else f"Enough trades and stable, but any edge is below the {s['mde']:.1f} bps this sample can detect.")
                        if s["mde"] is not None else "Any edge is too small to tell apart from zero.",
    }
    return {"primary": reasons[0], "label": INCONCLUSIVE[reasons[0]], "reasons": [{"key": r, "label": INCONCLUSIVE[r], "detail": detail[r]} for r in reasons]}


def verdict(ev: dict) -> dict:
    v = ev.get("validation") or {}
    iv = v.get("interval") or {}
    lo, hi, n = _num(iv.get("low")), _num(iv.get("high")), int(v.get("trades") or 0)
    if n < MIN_JUDGE or lo is None:
        key, why = "no_data", f"Only {n} trades on fresh data."
    elif hi < 0:
        key, why = "against", f"Even the optimistic end of the 90% range ({hi:+.1f} bps) loses money."
    elif lo > 0:
        key, why = "edge_but_rejected", f"The whole 90% range ({lo:+.1f} to {hi:+.1f} bps) is profitable; another gate rejected it."
    else:
        key, why = "inconclusive", f"The 90% range ({lo:+.1f} to {hi:+.1f} bps) includes both profit and loss."
    return {"key": key, "label": VERDICTS[key], "detail": why, "low": lo, "high": hi}


def cause(failed: str | None, s: dict, r: dict, c: dict, fam: dict | None = None, d: dict | None = None) -> str | None:
    if failed is None:
        return None
    if failed in ("lookahead", "leakage"):
        return "data"
    if failed == "discovery_fdr":
        return "luck"
    if failed == "sample":
        return "too_few"
    if failed in ("costs", "delay"):
        return "fragile"
    if failed == "regimes":
        return "regime"
    if failed == "months":
        return "month"
    if failed == "holdout":
        return "holdout"
    if failed == "validation_fdr" and fam and not fam.get("lead"):
        return "variant"
    # purged_cv, walk_forward, validation_fdr: say which underlying reason fits best.
    edge = (d or {}).get("edge")
    if edge == "uneconomic" or (edge is None and c["costs_killed_it"]):
        return "costs"
    if edge == "drift" or (d and d["mostly_drift"] and c["profitable_before_costs"]):
        return "drift"
    if s["unstable"]:
        return "unstable"
    if r["concentrated"]:
        return "regime"
    return "no_edge"


def diagnose(h: dict, cfg: dict, cost_bps: float | None = None, sessions: int | None = None) -> dict:
    """`h` has `status`, `failed_gate`, `evidence` and `discovery`, as stored on a hypothesis."""
    ev, gates = h.get("evidence") or {}, (h.get("evidence") or {}).get("gates") or []
    failed = h.get("failed_gate")
    c = cost_effect(ev, h.get("discovery") or {}, cost_bps)
    s = sample_and_stability(ev, int(cfg.get("min_trades", 40)), c["cost"], sessions)
    r = regime_concentration(ev, int(cfg.get("min_regime_trades", 10)), c["cost"])
    dr = drift(ev)
    fam = ev.get("family")
    vd = verdict(ev)
    et = edge_type(ev)
    dr = {**dr, "edge": et["key"]}
    key = cause(failed, s, r, c, fam, dr) if h.get("status") == "rejected" else None
    if key == "holdout" and ev.get("holdout_reused"):
        key = "reused"
    g = next((x for x in gates if x["key"] == failed), None)
    return {"failed": h.get("status") == "rejected", "failed_gate": failed, "failed_gate_name": g["name"] if g else None,
            "gate_detail": g["detail"] if g else None, "cause": key, "cause_label": CAUSES.get(key),
            "gates_failed": [x["name"] for x in gates if x["passed"] is False],
            "sample": s, "regime": r, "costs": c, "drift": dr, "family": fam, "verdict": vd, "edge": et,
            "inconclusive": why_inconclusive(s, vd, c["cost"], c["net"]), "validation": {k: (ev.get("validation") or {}).get(k) for k in
                                                                               ("trades", "gross", "net", "t", "gross_t", "interval", "gross_interval")},
            "family_q": next((x.get("value") for x in gates if x["key"] == "validation_fdr"), None)}


def job_report(hypotheses: list[dict], cfg: dict, cost_bps: float | None, summary: dict | None = None) -> dict:
    summary = summary or {}
    sessions = ((summary.get("periods") or {}).get("validation") or [None, None, None])[2]
    items = [{"id": h["id"], "title": h["title"], "engine": h["engine"], "status": h["status"], "spec": h.get("spec"),
              **diagnose(h, cfg, cost_bps, sessions)} for h in hypotheses]
    failed = [d for d in items if d["failed"]]
    count = lambda f: sum(1 for d in failed if f(d))
    by_cause = {}
    for d in failed:
        by_cause[d["cause_label"]] = by_cause.get(d["cause_label"], 0) + 1
    by_verdict = {}
    for d in failed:
        by_verdict[d["verdict"]["label"]] = by_verdict.get(d["verdict"]["label"], 0) + 1
    counts = {
        "candidates": len(items), "failed": len(failed),
        "by_cause": dict(sorted(by_cause.items(), key=lambda kv: -kv[1])),
        "by_verdict": dict(sorted(by_verdict.items(), key=lambda kv: -kv[1])),
        "too_few_trades": count(lambda d: d["sample"]["too_few"]),
        "unstable": count(lambda d: d["sample"]["unstable"]),
        "regime_concentrated": count(lambda d: d["regime"]["concentrated"]),
        "profitable_before_costs_only": count(lambda d: d["costs"]["costs_killed_it"]),
        "real_before_costs_only": count(lambda d: d["costs"]["costs_killed_it"] and d["costs"]["real_before_costs"]),
        "underpowered": count(lambda d: d["sample"]["evidence"] == "underpowered"),
        "by_edge": _tally(d["edge"]["label"] for d in items),
        "inconclusive": _tally(d["inconclusive"]["label"] for d in failed if d["inconclusive"]),
        "inconclusive_flags": _tally(r["label"] for d in failed if d["inconclusive"] for r in d["inconclusive"]["reasons"]),
        "mostly_drift": count(lambda d: d["drift"]["mostly_drift"]),
        "cost_bps": cost_bps, "cost_breakdown": summary.get("cost_breakdown"), "coverage": summary.get("coverage"),
    }
    out = {**counts, "families": families_of(items), "prior_runs": summary.get("prior_runs")}
    out["headline"] = headline(out)
    return {"summary": out, "items": items}


def headline(s: dict) -> str:
    if not s["failed"]:
        return "Nothing failed." if s["candidates"] else "No candidates reached validation."
    top, n = next(iter(s["by_cause"].items()))
    fams = s.get("families") or []
    parts = [f"{s['failed']} of {s['candidates']} candidates failed. The most common cause: {top.lower()} ({n})."]
    if fams and len(fams) < s["candidates"]:
        parts.append(f"The {s['candidates']} candidates are {len(fams)} independent ideas; the rest are variations of them.")
    if s["profitable_before_costs_only"]:
        parts.append(f"{s['profitable_before_costs_only']} made money before costs but not after"
                     + (f", {s['real_before_costs_only']} of them significantly." if s["real_before_costs_only"] else "."))
    inc = s["by_verdict"].get(VERDICTS["inconclusive"], 0) + s["by_verdict"].get(VERDICTS["no_data"], 0)
    if inc:
        parts.append(f"{inc} are inconclusive rather than disproven: more data could change the answer.")
    return " ".join(parts)


def _tally(labels) -> dict:
    out: dict = {}
    for x in labels:
        out[x] = out.get(x, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def families_of(items: list[dict]) -> list[dict]:
    """Families of related candidates, largest first, with what their members share."""
    groups: dict = {}
    for d in items:
        f = d.get("family")
        if f:
            groups.setdefault(f["family"], []).append(d)
    out = []
    for k, ds in groups.items():
        lead = next((d for d in ds if d["family"].get("lead")), ds[0])
        f = lead["family"]
        nets = [d["validation"]["net"] for d in ds if d.get("validation") and d["validation"].get("net") is not None]
        out.append({"family": k, "size": len(ds), "variants": len(ds) - 1, "lead_id": lead["id"], "lead_title": lead["title"], "lead_status": lead["status"],
                    "lead": {"validation": lead.get("validation"), "edge": lead.get("edge"), "verdict": lead.get("verdict"), "q": lead.get("family_q"),
                             "failed": lead.get("failed_gate_name"), "cause": lead.get("cause_label")},
                    "variant_net_range": [min(nets), max(nets)] if len(nets) > 1 else None,
                    "members": [{"id": d["id"], "title": d["title"], "status": d["status"], "net": (d.get("validation") or {}).get("net")} for d in ds],
                    "shared": f.get("shared") or [], "max_overlap": f.get("max_overlap"), "max_correlation": f.get("max_correlation"),
                    "max_conditions": f.get("max_conditions")})
    return sorted(out, key=lambda f: (-f["size"], f["family"]))

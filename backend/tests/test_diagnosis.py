"""The research diagnosis, the family correlation fix and family-level diversity on the shortlist."""
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from alpha_lab.data import synthetic
from alpha_lab.db import Hypothesis, Job, make_session
from alpha_lab.diagnosis import format_report, run, stability
from alpha_lab.research import Runner, create_job
from alpha_lab.validation import similarity
from alpha_lab.validation.gates import Trades


@pytest.fixture(scope="module")
def diag(tmp_path_factory):
    S = make_session(f"sqlite:///{tmp_path_factory.mktemp('d')}/d.db")
    with S() as s:
        synthetic.store(s, sessions=420, seed=3, edge_bps=45)
        i = create_job(s, "BANKNIFTY", {"engines": ["statistical", "timeseries"], "shortlist": 15, "bootstrap": 300}).id
    Runner(S, i).run()
    with S() as s:
        return S, i, run(s, i)


def test_diagnosis_never_reads_the_holdout(diag):
    S, i, d = diag
    with S() as s:
        per = s.get(Job, i).summary["periods"]
    assert d["periods"]["validation"][1] == per["validation"][1]
    assert d["coverage"]["sessions"] < per["holdout"][2] + per["validation"][2] + per["discovery"][2] + 40   # no holdout sessions loaded


def test_family_bookkeeping_is_consistent(diag):
    _, _, d = diag
    assert all(c["passed"] for c in d["dedup"]["checks"]), [c for c in d["dedup"]["checks"] if not c["passed"]]


def test_a_real_effect_shows_as_repeatable_before_costs(diag):
    _, _, d = diag
    assert any(f["verdict"] == "Repeatable before costs" for f in d["families"]["families"])


def test_cost_sensitivity_has_three_cases_in_order(diag):
    _, _, d = diag
    cases = d["costs"]["cases"]
    assert [c["case"] for c in cases] == ["Statutory and brokerage only", "Current assumption", "Measured spread"]
    assert cases[0]["cost"] == pytest.approx(cases[1]["cost"] - 2.0)
    assert cases[2]["cost"] is None and "Not available" in cases[2]["note"]
    assert cases[0]["leads_positive"] >= cases[1]["leads_positive"]
    assert "sensitivity check" in format_report(d)


def test_data_coverage_on_complete_data(diag):
    _, _, d = diag
    v = d["coverage"]
    assert v["full_sessions"] == v["sessions"] and v["signals_lost_to_gaps"] == 0 and len(v["rolls"]) > 0


def test_missing_bars_are_found_and_counted(diag):
    S, i, _ = diag
    from sqlalchemy import delete
    from alpha_lab.db import Bar
    with S() as s:
        day = pd.Timestamp(s.get(Job, i).summary["periods"]["validation"][0])
        s.execute(delete(Bar).where(Bar.symbol == "BANKNIFTY", Bar.kind == "FUT", Bar.ts >= (day + pd.Timedelta(hours=11)).to_pydatetime(),
                                    Bar.ts < (day + pd.Timedelta(hours=11, minutes=30)).to_pydatetime()))
        s.commit()
        v = run(s, i)["coverage"]
    assert v["gap_count"] == 1 and v["missing_bars"] >= 6 and v["full_sessions"] == v["sessions"] - 1


def blocks(means, n=40, sd=10.0, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-01-01", periods=len(means) * n)
    g = np.concatenate([rng.normal(m, sd, n) for m in means])
    return pd.DataFrame({"gross": g, "day": days, "cost": 8.0, "period": "validation"}), days


class Ctx:
    def __init__(self, days):
        self.val = days.to_numpy()
        self.cfg = type("C", (), {"min_trades": 40})()


@pytest.mark.parametrize("means,verdict", [([20, -20, 20, -20, 20], "Changing expectancy"), ([3, 3, 3, 3, 3], "Stable")])
def test_stability_tells_changing_expectancy_from_steady_results(means, verdict):
    t, days = blocks(means, sd=4.0)
    h = type("H", (), {"id": 1})()
    assert stability(Ctx(days), h, t)["verdict"] == verdict


def test_too_few_observations_is_its_own_finding():
    t, days = blocks([5, 5, 5, 5, 5], n=4)
    assert stability(Ctx(days), type("H", (), {"id": 1})(), t)["verdict"] == "Insufficient observations"


def tr(days, gross):
    return Trades(np.array(pd.to_datetime(days), dtype="datetime64[ns]"), np.array(gross, float), np.zeros(len(gross)))


def test_families_are_not_merged_by_days_neither_traded():
    # Two candidates that trade on different days, among many days other candidates traded.
    a = {"terms": [{"f": "a", "lo": 0, "hi": .2}], "direction": 1, "horizon": 12}
    b = {"terms": [{"f": "b", "lo": 0, "hi": .2}], "direction": 1, "horizon": 12}
    c = {"terms": [{"f": "c", "lo": 0, "hi": .2}], "direction": 1, "horizon": 12}
    rng = np.random.default_rng(1)
    da = [f"2026-01-{d:02d} 10:00" for d in range(5, 15)]
    db = [f"2026-02-{d:02d} 10:00" for d in range(5, 15)]
    dc = [f"2026-03-{d:02d} 10:00" for d in range(1, 29)]
    out = similarity.families([a, b, c], [tr(da, rng.normal(1, 1, 10)), tr(db, rng.normal(1, 1, 10)), tr(dc, rng.normal(0, 1, 28))], [3, 2, 1])
    assert len(out["families"]) == 3


def test_shortlist_caps_look_alike_candidates():
    from alpha_lab.config import ResearchConfig
    from alpha_lab.discovery.scorer import shortlist
    n = 12
    feats = pd.DataFrame({f"f{i}": np.random.default_rng(i).random(3000) for i in range(n)}
                         | {"base": np.random.default_rng(99).random(3000), "base2": np.random.default_rng(98).random(3000)})
    # Ten variations of one idea (two shared conditions, a different third), two unrelated ideas.
    proposals = [("x", [{"f": "base", "lo": 0, "hi": .5}, {"f": "base2", "lo": 0, "hi": .5}, {"f": f"f{i}", "lo": 0, "hi": .5}]) for i in range(10)]
    proposals += [("x", [{"f": "f10", "lo": .7, "hi": 1}]), ("x", [{"f": "f11", "lo": .7, "hi": 1}])]
    sc = pd.DataFrame([{"proposal": i, "engine": "x", "direction": 1, "horizon": 12, "rows": 500, "days": 100, "gross_bps": 5.0,
                        "t_net": 5.0 - .1 * i, "t_gross": 3.0, "t_excess": 2.0, "q_gross": .01, "q_excess": .05} for i in range(n)])
    got = shortlist(sc, proposals, feats, ResearchConfig(shortlist=12, family_cap=2), set())
    assert len(got) == 4 and {10, 11} <= set(got.proposal)


# ---------------------------------------------------------------- rebuilt families, regimes, power, variants
def test_rebuilt_families_match_a_job_built_with_the_corrected_rule(diag):
    _, _, d = diag
    b = d["rebuild"]
    assert b["rebuilt_families"] == b["recorded_families"] and b["moved"] == []
    assert all(r["direct"] for r in d["dedup"]["variants"])
    assert all(x["id"] != x["lead"] for x in b["transitive"])


def test_power_and_regimes_are_reported_for_every_lead(diag):
    _, _, d = diag
    n = len(d["families"]["families"])
    assert len(d["power"]["leads"]) == n and len(d["regimes"]["leads"]) == n
    assert d["power"]["edge"] == pytest.approx(d["costs"]["cases"][1]["cost"])
    assert all(m["kind"] in ("Trending up", "Trending down", "Range") for m in d["regimes"]["months"])
    text = format_report(d)
    for part in ("Regime attribution", "Statistical power", "Variants against their lead", "Rebuilt:"):
        assert part in text


def test_planted_effect_is_detectable_and_beats_its_benchmarks(diag):
    _, _, d = diag
    best = max(d["regimes"]["leads"], key=lambda r: r.get("gross_t") or -9)
    assert best["vs_drift_t"] > 1.645 and best["vs_time_of_day_t"] > 1.645
    p = next(r for r in d["power"]["leads"] if r["lead_id"] == best["lead_id"])
    assert p["detectable"] < best["gross"]


def test_power_needs_more_trades_when_results_are_noisier():
    from alpha_lab import diagnosis as D
    days = pd.bdate_range("2026-01-01", periods=200)
    out = []
    for sd in (10.0, 40.0):
        g = np.random.default_rng(1).normal(0, sd, 200)
        t = pd.DataFrame({"gross": g, "day": days, "period": "validation"})
        ctx = type("C", (), {"cfg": type("K", (), {"validation_fdr": .10})(), "val": days.to_numpy(), "famno": {1: 1}})()
        h = type("H", (), {"id": 1})()
        out.append(D.power(ctx, [h], {1: t}, edge=8.0, families=10)["leads"][0])
    assert out[1]["needed"] > 10 * out[0]["needed"] and out[1]["detectable"] > out[0]["detectable"]


def test_variant_fields_separate_a_copy_from_an_independent_idea():
    from alpha_lab import diagnosis as D
    days = pd.bdate_range("2026-01-01", periods=120)
    rng = np.random.default_rng(4)
    lead = rng.normal(2, 10, 120)
    mk = lambda g, off: pd.DataFrame({"ts": days + pd.Timedelta(minutes=off), "day": days, "gross": g, "period": "validation"})
    A = np.c_[np.ones(120), lead]
    e = rng.normal(0, 1, 120)
    e -= A @ np.linalg.lstsq(A, e, rcond=None)[0]       # noise the lead cannot explain, but with no average of its own
    tr = {1: mk(lead, 0), 2: mk(lead * 1.2 + e, 5), 3: mk(rng.normal(9, 10, 120), 10)}
    H = lambda i: type("H", (), {"id": i})()
    ctx = type("C", (), {"cfg": type("K", (), {"validation_fdr": .10})(), "members": {1: [H(1), H(2), H(3)]},
                          "leads_by_family": {1: 1}, "famno": {1: 1, 2: 1, 3: 1}})()
    rows = {r["variant_id"]: r for r in D.variants(ctx, tr, {})}
    assert rows[2]["verdict"] in ("Adds nothing beyond the lead", "Earns alone, but its lead explains it")
    assert rows[2]["beta_to_lead"] == pytest.approx(1.2, abs=.05)
    assert rows[3]["verdict"].startswith("Distinct")
    assert {"standalone", "own", "beyond", "beyond_q"} <= set(rows[3])


def test_special_sessions_are_set_aside_in_new_jobs():
    from alpha_lab.data.store import Dataset, drop_short_sessions
    idx = pd.date_range("2026-01-05 09:15", periods=75, freq="5min").append(pd.date_range("2026-01-06 18:15", periods=13, freq="5min"))
    fut = pd.DataFrame({"close": 1.0}, index=idx)
    ds, special = drop_short_sessions(Dataset("BANKNIFTY", fut, pd.DataFrame(), pd.DataFrame(index=idx), ("x",)), 30)
    assert special == [{"day": "2026-01-06", "bars": 13}] and len(ds.fut) == 75
    assert drop_short_sessions(ds, 0)[1] == []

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

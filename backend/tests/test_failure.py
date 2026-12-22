import pytest

from alpha_lab.validation import failure as F

CFG = {"min_trades": 40, "min_regime_trades": 10}


def gates(failed):
    keys = ["lookahead", "leakage", "discovery_fdr", "purged_cv", "sample", "walk_forward", "validation_fdr", "costs", "delay",
            "regimes", "months", "holdout"]
    out, hit = [], False
    for k in keys:
        hit = hit or k == failed
        out.append({"key": k, "name": k, "detail": f"{k} detail", "passed": None if k == "holdout" else not (k == failed)})
    return out


def hyp(failed="walk_forward", net=-2.0, gross=6.0, t=-0.8, trades=120, low=-6.0, high=2.0, folds=(1, -1, 2, -2, 1), regimes=None):
    return {"status": "rejected", "failed_gate": failed, "discovery": {"gross": 9.0, "net": 1.0},
            "evidence": {"gates": gates(failed), "validation": {"net": net, "gross": gross, "t": t, "trades": trades, "interval": {"low": low, "high": high}},
                         "wf_folds": [{"trades": 20, "net": f} for f in folds], "cv_folds": [],
                         "regimes": regimes or [{"regime": "Calm, rising", "trades": 60, "net": -1.0}, {"regime": "Volatile, falling", "trades": 60, "net": -3.0}],
                         "months": [{"month": "2026-01", "net": 10.0}, {"month": "2026-02", "net": -5.0}]}}


def test_real_before_costs_but_not_after():
    d = F.diagnose(hyp(net=-1.0, gross=7.0, t=-0.5, folds=(1, 1, 1, -.2, 1)), CFG, 8.0)
    assert d["cause"] == "costs" and d["costs"]["costs_killed_it"] and d["costs"]["real_before_costs"]
    assert d["costs"]["cost"] == pytest.approx(8.0)


def test_unstable_expectancy_is_told_apart_from_costs():
    d = F.diagnose(hyp(net=-1.0, gross=-0.5, folds=(9, -8, 7, -9, 8)), CFG, .5)
    assert d["cause"] == "unstable" and d["sample"]["unstable"]


def test_too_few_trades_and_how_many_would_be_needed():
    d = F.diagnose(hyp("sample", net=4.0, gross=12.0, t=1.0, trades=25, low=-3, high=11), CFG, 8.0)
    assert d["cause"] == "too_few" and d["sample"]["too_few"]
    assert d["sample"]["trades_needed"] == pytest.approx(25 * 1.645 ** 2, abs=1)
    assert d["verdict"]["key"] == "inconclusive"


def test_profit_from_one_regime_is_flagged():
    r = [{"regime": "Volatile, rising", "trades": 40, "net": 15.0}, {"regime": "Calm, falling", "trades": 40, "net": -6.0},
         {"regime": "Normal, rising", "trades": 40, "net": -7.5}]
    d = F.diagnose(hyp(net=.5, gross=8.5, t=.2, regimes=r, folds=(1, 1, 1, 1, -1)), CFG, 8.0)
    assert d["regime"]["concentrated"] and d["regime"]["best"] == "Volatile, rising"
    assert d["cause"] == "costs"          # real before costs (t 3.4), not after; the regime is reported as a flag


@pytest.mark.parametrize("low,high,trades,key", [(-9, -1, 200, "against"), (-3, 4, 200, "inconclusive"), (1, 6, 200, "edge_but_rejected"),
                                                 (-3, 4, 5, "no_data")])
def test_verdict_separates_disproven_from_inconclusive(low, high, trades, key):
    assert F.verdict(hyp(low=low, high=high, trades=trades)["evidence"])["key"] == key


def test_accepted_hypotheses_are_not_failures():
    h = hyp()
    h["status"], h["failed_gate"] = "accepted", None
    assert F.diagnose(h, CFG, 8.0)["failed"] is False


def test_job_report_headline_counts():
    r = F.job_report([{"id": 1, "title": "a", "engine": "x", **hyp(net=-1.0, gross=7.0, t=-.5, folds=(1, 1, 1, -.2, 1))},
                      {"id": 2, "title": "b", "engine": "x", **hyp("sample", trades=20, low=-3, high=11)}], CFG, 8.0)
    s = r["summary"]
    assert s["failed"] == 2 and s["profitable_before_costs_only"] == 2 and "2 of 2 candidates failed" in s["headline"]

"""Cost decomposition, search coverage, hypothesis families, drift and research observations."""
from datetime import date

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from alpha_lab import costs
from alpha_lab.config import ResearchConfig
from alpha_lab.cost_report import format_report, report
from alpha_lab.db import FutureQuote
from alpha_lab.discovery.scorer import coverage, shortlist
from alpha_lab.validation import failure, similarity
from alpha_lab.validation.gates import Trades


def test_cost_parts_add_up_and_stt_dominates():
    b = costs.futures_breakdown(57000, "BANKNIFTY", date(2026, 12, 21))
    assert b["total"] == pytest.approx(costs.futures_cost_bps(57000, "BANKNIFTY", date(2026, 12, 21)))
    assert b["stt"] == pytest.approx(5.0) and b["slippage"] == 2.0
    assert b["total"] == pytest.approx(b["statutory"] + b["brokerage"] + b["slippage"])
    before = costs.futures_breakdown(57000, "BANKNIFTY", date(2026, 3, 31))
    assert before["stt"] == pytest.approx(2.0)


def test_option_route_is_priced_on_premium_not_notional():
    o = costs.option_round_trip_bps(300, 1.0, 57000, .5, "BANKNIFTY", date(2026, 12, 21))
    assert o["spread"] == pytest.approx(2 * 1.0 / (.5 * 57000) * 1e4)
    assert 0 < o["charges"] < 2


def test_cost_report_uses_measured_spread_when_there_is_one(market, tmp_path):
    import sqlite3
    from alpha_lab.db import make_session
    src = sqlite3.connect(market[0].kw["bind"].url.database)
    dst = sqlite3.connect(tmp_path / "c.db")
    src.backup(dst), src.close(), dst.close()
    S = make_session(f"sqlite:///{tmp_path}/c.db")
    with S() as s:
        assert report(s, "BANKNIFTY")["measured_spread"] is None
        for k in range(20):
            s.add(FutureQuote(symbol="BANKNIFTY", ts=pd.Timestamp("2026-12-21 10:00") + pd.Timedelta(minutes=5 * k), bid=57000, ask=57002))
        s.commit()
        r = report(s, "BANKNIFTY")
    assert r["measured_spread"]["median"] == pytest.approx(1 / 57001 * 1e4, rel=1e-3)
    assert r["measured_total"] < r["breakdown"]["total"]
    assert "Measured futures spread" in format_report(r) and "at-the-money option" in format_report(r)


def scores_frame():
    rows = []
    for d in (1, -1):
        for h in (3, 6, 12):
            for k in range(30):
                t_net = (3.0 if (d, h) == (1, 12) else 1.0) - k * .05     # long 60m beats everything
                rows.append({"proposal": len(rows), "engine": "x", "direction": d, "horizon": h, "rows": 500, "days": 100,
                             "gross_bps": 5.0, "t_net": t_net, "t_gross": 3.0, "t_excess": 2.0, "q_gross": .01, "q_excess": .05})
    return pd.DataFrame(rows)


def test_shortlist_gives_every_direction_and_horizon_places():
    sc = scores_frame()
    n = len(sc)
    feats = pd.DataFrame({f"f{i}": np.random.default_rng(i).random(2000) for i in range(n)})
    proposals = [("x", [{"f": f"f{i}", "lo": 0, "hi": .3}]) for i in range(n)]
    cfg = ResearchConfig(shortlist=24)
    got = shortlist(sc, proposals, feats, cfg, set())
    cells = got.groupby(["direction", "horizon"]).size()
    assert len(cells) == 6 and cells.min() >= 4
    cfg.balance_shortlist = False
    got = shortlist(sc, proposals, feats, cfg, set())
    assert set(zip(got.direction, got.horizon)) == {(1, 12)}


def test_coverage_reports_every_cell_and_the_hold_only_drift():
    sc = scores_frame()
    idx = pd.date_range("2026-01-05 09:15", periods=750, freq="5min")
    feats = pd.DataFrame(index=idx)
    fwd = {h: np.full(750, .0004) for h in (3, 6, 12)}
    cov = coverage(sc, sc.iloc[:5], feats, fwd, 8.0)
    assert len(cov) == 6
    long60 = next(c for c in cov if c["direction"] == "long" and c["horizon"] == 12)
    short60 = next(c for c in cov if c["direction"] == "short" and c["horizon"] == 12)
    assert long60["baseline_bps"] == pytest.approx(4.0) and short60["baseline_bps"] == pytest.approx(-4.0)


def spec(*terms, d=1, h=12):
    return {"terms": [{"f": f, "lo": lo, "hi": hi} for f, lo, hi in terms], "direction": d, "horizon": h}


def tr(times, gross):
    return Trades(np.array(pd.to_datetime(times), dtype="datetime64[ns]"), np.array(gross, float), np.zeros(len(gross)))


def test_variants_form_one_family_led_by_the_strongest_on_discovery():
    a = spec(("vol_cusum", .67, 1), ("price_efficiency_36", 0, .33), ("x", 0, .2))
    b = spec(("vol_cusum", .67, 1), ("price_efficiency_36", 0, .33), ("y", .8, 1))
    c = spec(("rel_gap_6", .8, 1))
    days = [f"2026-01-{d:02d} 10:00" for d in range(5, 25)]
    rng = np.random.default_rng(0)
    out = similarity.families([a, b, c], [tr(days[:10], rng.normal(size=10)), tr(days[10:], rng.normal(size=10)), tr(days[:3], [1, 2, 3])], [2.0, 3.0, 1.0])
    assert len(out["families"]) == 2
    fam = out["member"][0]
    assert fam["lead"] == 1 and sorted(fam["members"]) == [0, 1] and set(fam["shared"]) == {"vol_cusum", "price_efficiency_36"}


def test_families_do_not_chain_and_never_mix_directions():
    # a~b share conditions, b~c share conditions, a and c share nothing.
    a = spec(("p", 0, .3), ("q", 0, .3), ("r", 0, .3))
    b = spec(("q", 0, .3), ("r", 0, .3), ("s", 0, .3))
    c = spec(("r", 0, .3), ("s", 0, .3), ("t", 0, .3))
    short = spec(("p", 0, .3), ("q", 0, .3), ("r", 0, .3), d=-1)
    empty = [tr([], []) for _ in range(4)]
    out = similarity.families([a, b, c, short], empty, [3.0, 2.0, 1.0, 2.5])
    lead_of = {i: out["member"][i]["lead"] for i in range(4)}
    assert lead_of[1] == 0 and lead_of[2] == 2 and lead_of[3] == 3


def test_same_trades_in_different_words_are_one_family():
    a, b = spec(("p", 0, .3)), spec(("z", .7, 1))
    days = [f"2026-01-{d:02d} 10:00" for d in range(5, 25)]
    out = similarity.families([a, b], [tr(days, np.ones(20)), tr(days[:15], np.ones(15))], [2.0, 1.0])
    assert len(out["families"]) == 1 and out["families"][0]["max_overlap"] == 1.0


def evidence(gross, net, base, t=-.5, trades=100, family=None):
    return {"status": "rejected", "failed_gate": "walk_forward", "discovery": {},
            "evidence": {"gates": [{"key": "walk_forward", "name": "Walk-forward", "detail": "x", "passed": False}],
                         "validation": {"gross": gross, "net": net, "t": t, "trades": trades, "interval": {"low": -5, "high": 3}},
                         "baseline": {"gross": base, "t": 1.0, "excess": gross - base}, "wf_folds": [], "cv_folds": [], "regimes": [],
                         "family": family}}


def test_a_long_that_only_rides_the_drift_is_named_as_drift():
    d = failure.diagnose(evidence(4.0, -4.0, 3.5), {}, 8.0, 150)
    assert d["drift"]["mostly_drift"] and d["cause"] == "drift"
    d = failure.diagnose(evidence(4.0, -4.0, .5), {}, 8.0, 150)
    assert not d["drift"]["mostly_drift"] and d["cause"] == "no_edge"        # +4 on a standard error of 8 is no edge
    d = failure.diagnose(evidence(12.0, 4.0, .5, t=1.0), {}, 8.0, 150)
    assert d["edge"]["key"] == "uneconomic" and d["cause"] == "costs"


def test_variants_are_reported_as_such():
    h = evidence(4.0, -4.0, 0)
    h["failed_gate"] = "validation_fdr"
    h["evidence"]["gates"] = [{"key": "validation_fdr", "name": "Significant on fresh data", "detail": "x", "passed": False}]
    h["evidence"]["family"] = {"family": 2, "lead": False}
    assert failure.diagnose(h, {}, 8.0, 150)["cause"] == "variant"


def test_sample_adequacy_gives_the_smallest_detectable_edge_and_sessions_needed():
    d = failure.diagnose(evidence(10.0, 2.0, 0, t=.5, trades=60), {"min_trades": 40}, 8.0, 150)
    s = d["sample"]
    se = 2.0 / .5
    assert s["mde"] == pytest.approx(2.485 * se) and s["evidence"] == "underpowered"
    assert s["trades_needed"] == int(np.ceil((1.645 * se * np.sqrt(60) / 2.0) ** 2))
    assert s["sessions_needed"] == int(np.ceil(s["trades_needed"] / (60 / 150)))

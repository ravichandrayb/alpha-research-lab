"""Measured spreads, entry and exit costs, gross versus net, inconclusive reasons and holdout reuse."""
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from alpha_lab.config import ResearchConfig
from alpha_lab.db import FutureQuote, make_session
from alpha_lab.execution import CostModel, SpreadTable, bucket, load_quotes
from alpha_lab.research import cost_series
from alpha_lab.validation import failure
from alpha_lab.validation.gates import _already_seen

IDX = pd.date_range("2026-12-21 09:15", periods=75, freq="5min")
FUT = pd.DataFrame({"close": np.full(75, 57000.0)}, index=IDX)


def quotes(session, days=12, morning=6.0, later=2.0):
    """Spread of `morning` points before 09:45 and `later` points after, on 57,000."""
    for d in pd.bdate_range("2026-11-02", periods=days):
        for t in pd.date_range(d + pd.Timedelta(hours=9, minutes=16), d + pd.Timedelta(hours=15, minutes=29), freq="150s"):
            w = morning if t.hour == 9 and t.minute < 45 else later
            session.add(FutureQuote(symbol="BANKNIFTY", ts=t.to_pydatetime(), bid=57000 - w / 2, ask=57000 + w / 2))
    session.commit()


def test_assumed_mode_matches_the_old_cost_exactly():
    cfg = ResearchConfig()
    total, var = CostModel("BANKNIFTY", cfg, date(2026, 12, 21)).round_trip(FUT, None, 12)
    assert np.allclose(total, cost_series(FUT, cfg, date(2026, 12, 21))) and np.allclose(var, 2.0)


def test_measured_spread_replaces_the_assumption_and_is_not_added_to_it(tmp_path):
    S = make_session(f"sqlite:///{tmp_path}/q.db")
    with S() as s:
        quotes(s)
        q = load_quotes(s, "BANKNIFTY")
        assert q.spread_bps.max() == pytest.approx(6 / 57000 * 1e4)
        m = CostModel.from_db(s, "BANKNIFTY", ResearchConfig(min_quotes=100, min_quote_sessions=5), date(2026, 12, 21))
    assert m.measured
    total, var = m.round_trip(FUT, None, 3)
    early, late = 3 / 57000 * 1e4, 1 / 57000 * 1e4               # half-spreads
    # Signal at 09:15: enters 09:20 (wide), leaves 09:35 (wide). Signal at 11:00: both narrow.
    assert var[0] == pytest.approx(2 * early + 2 * .25)
    i = IDX.get_loc(pd.Timestamp("2026-12-21 11:00"))
    assert var[i] == pytest.approx(2 * late + 2 * .25)
    fixed = total[i] - var[i]
    assert fixed == pytest.approx(5.93, abs=.01) and total[i] < 7.93     # no double count of spread on top of slippage


def test_entry_and_exit_are_priced_at_their_own_times(tmp_path):
    S = make_session(f"sqlite:///{tmp_path}/q.db")
    with S() as s:
        quotes(s)
        m = CostModel.from_db(s, "BANKNIFTY", ResearchConfig(min_quotes=100, min_quote_sessions=5, impact_bps=0), date(2026, 12, 21))
    i = IDX.get_loc(pd.Timestamp("2026-12-21 09:30"))      # enters 09:35 (wide), leaves 09:50 (narrow)
    _, var = m.round_trip(FUT, None, 3)
    assert var[i] == pytest.approx((3 + 1) / 57000 * 1e4)


def test_too_few_quotes_keep_the_assumption(tmp_path):
    S = make_session(f"sqlite:///{tmp_path}/q.db")
    with S() as s:
        quotes(s, days=2)
        assert not CostModel.from_db(s, "BANKNIFTY", ResearchConfig(), date(2026, 12, 21)).measured
        with pytest.raises(ValueError):
            CostModel.from_db(make_session(f"sqlite:///{tmp_path}/e.db")(), "BANKNIFTY", ResearchConfig(spread_source="measured"), date(2026, 12, 21))


def test_spread_report_profiles_time_of_day_open_and_close(market, tmp_path):
    import sqlite3
    from alpha_lab.cost_report import format_report, report
    src = sqlite3.connect(market[0].kw["bind"].url.database)
    dst = sqlite3.connect(tmp_path / "c.db")
    src.backup(dst), src.close(), dst.close()
    S = make_session(f"sqlite:///{tmp_path}/c.db")
    with S() as s:
        quotes(s)
        r = report(s, "BANKNIFTY")
    f = r["measured_spread"]["full"]
    assert f["p95"] >= f["p90"] >= f["median"]
    first = next(x for x in r["profile"]["by_part"] if x["part"] == "First 30 minutes")
    rest = next(x for x in r["profile"]["by_part"] if x["part"] == "Rest of the day")
    assert first["median"] > rest["median"]
    assert r["profile"]["by_time"][0]["slot"] == "09:15-09:45"
    text = format_report(r)
    assert "never added on top" in text and "95th" in text and "proxy" in text


def ev(gross, net, gt, base=0.0, low=-1.0, high=3.0, trades=120, et=None):
    return {"validation": {"gross": gross, "net": net, "t": net / 4 if net else .1, "gross_t": gt, "trades": trades, "interval": {"low": low, "high": high}},
            "baseline": {"gross": base, "excess": gross - base, "excess_t": et}}


@pytest.mark.parametrize("e,key", [(ev(12, 4, 4, low=1), "economic"), (ev(6, -2, 3, et=2.5), "uneconomic"),
                                   (ev(6, -2, 3, base=5, et=.3), "drift"), (ev(1, -7, .4, et=.2), "none"), (ev(1, -7, .4, trades=5), "unknown")])
def test_gross_and_net_are_judged_separately(e, key):
    assert failure.edge_type(e)["key"] == key


def sample(trades=100, too_few=False, mde=5.0, unstable=False):
    return {"trades": trades, "min_trades": 40, "too_few": too_few, "mde": mde, "unstable": unstable, "folds": 10, "folds_profitable": 5}


@pytest.mark.parametrize("s,first,count", [(sample(trades=20, too_few=True, mde=20), "insufficient_trades", 2),
                                           (sample(mde=12), "weak_power", 1), (sample(unstable=True), "unstable", 1),
                                           (sample(), "small_effect", 1)])
def test_every_inconclusive_result_says_why(s, first, count):
    w = failure.why_inconclusive(s, {"key": "inconclusive"}, 8.0)
    assert w["primary"] == first and len(w["reasons"]) == count and all(r["detail"] for r in w["reasons"])
    assert failure.why_inconclusive(s, {"key": "against"}, 8.0) is None


def test_an_idea_already_judged_on_the_holdout_cannot_pass_on_it_again():
    old = {"terms": [{"f": "a", "lo": 0, "hi": .2}, {"f": "b", "lo": .8, "hi": 1}], "direction": 1, "horizon": 12}
    seen = [{"signature": "s1", "job_id": 1, "hypothesis_id": 7, "spec": old}]
    variant = {**old, "terms": old["terms"] + [{"f": "c", "lo": 0, "hi": .5}], "horizon": 24}
    other = {"terms": [{"f": "x", "lo": 0, "hi": .2}], "direction": 1, "horizon": 12}
    assert _already_seen(old, "s1", seen)["same"] is True
    assert _already_seen(variant, "s2", seen) == {"job_id": 1, "hypothesis_id": 7, "same": False}
    assert _already_seen(other, "s3", seen) is None
    assert _already_seen({**old, "direction": -1}, "s4", seen) is None


def test_new_columns_are_added_to_an_existing_database(tmp_path):
    import sqlite3
    db = tmp_path / "old.db"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE paper_positions (id INTEGER PRIMARY KEY, strategy_id INTEGER NOT NULL, status VARCHAR(10) NOT NULL, direction INTEGER NOT NULL,"
              " signal_ts DATETIME NOT NULL, entry_due DATETIME NOT NULL, exit_due DATETIME NOT NULL, qty INTEGER NOT NULL)")
    c.commit(), c.close()
    make_session(f"sqlite:///{db}")
    cols = {r[1] for r in sqlite3.connect(db).execute("PRAGMA table_info(paper_positions)")}
    assert {"entry_spread_bps", "exit_spread_bps", "cost_bps"} <= cols

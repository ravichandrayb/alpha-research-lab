from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select, update

from alpha_lab.config import ResearchConfig
from alpha_lab.db import Bar, Decision, Hypothesis, Job, PaperPosition, Strategy
from alpha_lab.paper import engine as paper
from alpha_lab.paper.decay import assess
from alpha_lab.research import cost_series
from alpha_lab.strategy import spreads
from alpha_lab.strategy.rules import forward_returns, freeze, mask, take_trades

SPEC = {"terms": [{"f": "price_ret_6", "lo": 0, "hi": .2}, {"f": "oi_change_6", "lo": .5, "hi": 1.0}], "direction": 1, "horizon": 6}


@pytest.fixture
def copy(market, tmp_path):
    """A private copy of the simulated market that a test may change."""
    import sqlite3
    from alpha_lab.db import make_session
    S0, ds, f = market
    src = sqlite3.connect(S0.kw["bind"].url.database)
    dst = sqlite3.connect(tmp_path / "c.db")
    src.backup(dst)
    src.close(), dst.close()
    return make_session(f"sqlite:///{tmp_path}/c.db"), ds, f


def add_strategy(S, f, **kw):
    rule = {**freeze(SPEC, f), "costs": {"slippage_bps": 1.0, "lots": 1, "mode": "current"}}
    with S() as s:
        j = Job(symbol="BANKNIFTY", config={})
        s.add(j), s.flush()
        h = Hypothesis(job_id=j.id, signature="x", symbol="BANKNIFTY", engine="t", title="t", spec=SPEC, status="accepted")
        s.add(h), s.flush()
        st = Strategy(**{**dict(hypothesis_id=h.id, signature="x", version=1, symbol="BANKNIFTY", title="t", rule=rule, score=1, synthetic=True,
                                expectancy={"net": 6.0, "std": 25.0}), **kw})
        s.add(st), s.commit()
        return st.id


def run(S, i, days, live=False):
    with S() as s:
        st = paper.start(s, i, at=days[0].to_pydatetime(), demo=True)
        for d in days:
            paper.process(s, st, (d + timedelta(hours=15, minutes=31)).to_pydatetime(), live=live)
        return st.status


def test_paper_replay_matches_the_backtest_trade_for_trade(copy, monkeypatch):
    S, ds, f = copy
    monkeypatch.setattr(paper, "assess", lambda n, e: {"status": "healthy"})      # never suspend here
    i = add_strategy(S, f)
    days = pd.DatetimeIndex(np.unique(f.index.normalize()))[70:100]
    run(S, i, days)
    window = f.index.normalize().isin(days)
    fwd = forward_returns(ds.fut, 6)
    rule = freeze(SPEC, f)
    k = np.flatnonzero(window)[take_trades(mask(rule, f)[window], fwd[window], 6)]
    net = fwd[k] * 1e4 - cost_series(ds.fut, ResearchConfig(), date.today())[k]
    with S() as s:
        got = s.scalars(select(PaperPosition).order_by(PaperPosition.id)).all()
    assert len(k) > 30 and [p.signal_ts for p in got] == [t.to_pydatetime() for t in f.index[k]]
    assert all(p.status == "closed" for p in got)
    assert np.allclose([p.net_bps for p in got], net, atol=.05)


def test_paper_processing_is_idempotent(copy):
    S, _, f = copy
    i = add_strategy(S, f)
    days = pd.DatetimeIndex(np.unique(f.index.normalize()))[70:72]
    run(S, i, days)
    with S() as s:
        n = len(s.scalars(select(PaperPosition)).all())
        assert paper.process(s, s.get(Strategy, i), (days[-1] + timedelta(hours=15, minutes=31)).to_pydatetime(), live=False) == 0
        assert len(s.scalars(select(PaperPosition)).all()) == n


def test_simulated_strategies_cannot_go_live(copy):
    S, _, f = copy
    i = add_strategy(S, f)
    with S() as s, pytest.raises(paper.PaperError, match="simulated"):
        paper.start(s, i)


def test_stale_data_means_hold(copy):
    S, ds, f = copy
    i = add_strategy(S, f, synthetic=False)
    with S() as s:
        s.execute(update(Bar).values(source="import")), s.commit()
        last = ds.fut.index[-1].to_pydatetime()
        st = paper.start(s, i, at=last)
        st.last_bar = last
        now = last + timedelta(minutes=40)
        assert paper.process(s, st, now) == 0
        d = s.scalars(select(Decision)).all()[-1]
        assert d.action == "HOLD" and "stale" in d.reason
        # Even a genuine BUY is shown as HOLD once it is old.
        s.add(Decision(strategy_id=i, ts=now, action="BUY", reason="x")), s.commit()
        assert paper.current_action(s, st, now)["action"] == "BUY"
        assert paper.current_action(s, st, now + timedelta(minutes=30))["action"] == "HOLD"


def test_signals_missed_while_offline_are_not_traded(copy):
    S, ds, f = copy
    i = add_strategy(S, f, synthetic=False)
    days = pd.DatetimeIndex(np.unique(f.index.normalize()))[70:75]
    with S() as s:
        s.execute(update(Bar).values(source="import")), s.commit()
        st = paper.start(s, i, at=days[0].to_pydatetime())
        paper.process(s, st, (days[-1] + timedelta(hours=18)).to_pydatetime(), live=True)
        assert s.scalars(select(PaperPosition)).all() == []


def test_missing_bar_means_hold(copy):
    S, ds, f = copy
    i = add_strategy(S, f)
    days = pd.DatetimeIndex(np.unique(f.index.normalize()))[70:71]
    from sqlalchemy import delete
    with S() as s:
        s.execute(delete(Bar).where(Bar.ts == (days[0] + timedelta(hours=11)).to_pydatetime())), s.commit()
    run(S, i, days)
    with S() as s:
        assert any("missing" in d.reason for d in s.scalars(select(Decision)))


def leg(side, k, right="PE", qty=30, exp="2026-01-27"):
    return {"side": side, "right": right, "strike": k, "expiry": exp, "qty": qty}


@pytest.mark.parametrize("legs", [[leg("SELL", 100)], [leg("SELL", 100), leg("BUY", 95, "CE")], [leg("SELL", 100), leg("BUY", 95, qty=15)],
                                  [leg("SELL", 100), leg("BUY", 95, exp="2026-02-24")], []])
def test_uncovered_option_selling_is_impossible(legs):
    with pytest.raises(spreads.RiskError):
        spreads.assert_defined_risk(legs)


def test_spread_buys_at_ask_and_sells_at_bid():
    exp = date(2026, 1, 27)
    q = pd.DataFrame([{"ts": pd.Timestamp("2026-01-05 10:00"), "expiry": exp, "strike": k, "right": r, "bid": 10., "ask": 11., "ltp": 10.5}
                      for k in (90., 95., 100., 105., 110.) for r in ("CE", "PE")])
    legs = spreads.build(q, 100, 1, "credit_spread", "BANKNIFTY", date(2026, 1, 5))
    assert [(l["side"], l["strike"], l["right"]) for l in legs] == [("SELL", 100, "PE"), ("BUY", 90, "PE")]
    a, b = spreads.fill(legs, q, False), spreads.fill(legs, q, True)
    assert a == [10, 11] and b == [11, 10]
    r = spreads.pnl(legs, a, b, date(2026, 12, 1))
    assert r["gross"] == -60 and r["cost"] > 80 * 1.18          # four orders at Rs 20 plus GST at least
    assert spreads.latest_quotes(q, pd.Timestamp("2026-01-05 10:16")) is None


def test_failed_spread_replay_blocks_that_structure(copy):
    S, _, f = copy
    i = add_strategy(S, f, spread_replay={"credit_spread": {"passed": False}})
    with S() as s, pytest.raises(paper.PaperError, match="did not pass"):
        paper.start(s, i, "credit_spread", demo=True)


def test_decay_monitor_tells_a_dead_edge_from_a_living_one():
    exp, dead, alive = {"net": 10.0, "std": 25.0}, 0, 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        dead += assess(list(rng.normal(-5, 25, 100)), exp)["status"] == "decayed"
        alive += assess(list(rng.normal(10, 25, 100)), exp)["status"] == "decayed"
    assert dead > 180 and alive < 20
    assert assess([1.0] * 3, exp)["status"] == "collecting"

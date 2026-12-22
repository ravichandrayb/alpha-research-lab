"""Registered hypotheses: frozen settings, one correction over every registration, the holdout
opened at most once and only after passing on development, no look-ahead, no trade on bad quotes."""
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from alpha_lab import prereg
from alpha_lab.data import synthetic
from alpha_lab.db import HoldoutLook, Registration, make_session


@pytest.fixture(scope="module")
def S(tmp_path_factory):
    S = make_session(f"sqlite:///{tmp_path_factory.mktemp('r')}/r.db")
    with S() as s:
        synthetic.store(s, sessions=320, seed=7)
    return S


def test_registration_freezes_settings_and_periods(S):
    with S() as s:
        a = prereg.register(s, "BANKNIFTY", "daily_trend")
        b = prereg.register(s, "BANKNIFTY", "daily_trend")
        c = prereg.register(s, "BANKNIFTY", "daily_trend", {"lookback": 10})
        assert a.id == b.id and c.id != a.id and c.signature != a.signature
        p = a.periods
        assert p["development"][1] < p["holdout"][0] <= p["holdout"][1] < p["forward_from"]
        with pytest.raises(ValueError):
            prereg.register(s, "BANKNIFTY", "no_such_idea")


def test_every_registration_counts_in_the_correction(S):
    with S() as s:
        for k in prereg.CATALOG:
            prereg.register(s, "BANKNIFTY", k)
        d = prereg.run(s, "BANKNIFTY")
        regs = d["registrations"]
        assert len(regs) == 4                                  # three catalogue ideas plus the lookback-10 variant
        for r in regs:
            res = r["result"]
            assert res["status"] and res["q"] >= res["development"].get("p", 0) - 1e-12
            if res["development"]["trades"]:
                assert res["development"]["cost"] > 0          # costs are always charged
        assert "Every registration counts" in prereg.format_report(d)


def _fake(net, key):
    def fn(D, p):
        days = pd.DatetimeIndex(np.unique(D.fut.index.normalize()))
        rng = np.random.default_rng(0)
        g = rng.normal(net + 2, 5, len(days))
        return prereg._finish([{"day": d, "end": d, "gross": x, "cost": 2.0} for d, x in zip(days, g)])
    return prereg.Definition(key, key, "test", "futures", "bps", {"x": net}, fn, 5.0)


def test_holdout_is_opened_once_and_only_after_passing(S, monkeypatch):
    monkeypatch.setitem(prereg.CATALOG, "strong", _fake(6.0, "strong"))
    monkeypatch.setitem(prereg.CATALOG, "nothing", _fake(-1.0, "nothing"))
    with S() as s:
        strong = prereg.register(s, "NIFTY", "strong")
        prereg.register(s, "NIFTY", "nothing")
        d1 = {r["key"]: r for r in prereg.run(s, "NIFTY")["registrations"]}
        assert d1["strong"]["holdout"] is not None and d1["nothing"]["holdout"] is None
        assert d1["strong"]["result"]["status"].startswith("Passed the holdout")
        first = d1["strong"]["holdout"]["opened"]
        d2 = {r["key"]: r for r in prereg.run(s, "NIFTY")["registrations"]}
        assert d2["strong"]["holdout"]["opened"] == first     # not reopened
        looks = list(s.scalars(select(HoldoutLook).where(HoldoutLook.signature == strong.signature)))
        assert len(looks) == 1 and looks[0].job_id == -strong.id


def test_daily_trend_uses_no_future_prices(S):
    with S() as s:
        D = prereg.load_data(s, "BANKNIFTY", prereg.ResearchConfig(symbol="BANKNIFTY"), False)
    a = prereg.daily_trend(D, {"lookback": 20})
    cut = pd.Timestamp(np.unique(D.fut.index.normalize())[200])
    D.fut.loc[D.fut.index >= cut, ["open", "close"]] *= 1.3
    D.spot.loc[D.spot.index >= cut, ["open", "close"]] *= 0.7
    b = prereg.daily_trend(D, {"lookback": 20})
    before = lambda t: t[pd.DatetimeIndex(t.end) < cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(before(a), before(b))


def test_premium_selling_needs_valid_quotes_and_charges_the_spread(S):
    with S() as s:
        D = prereg.load_data(s, "BANKNIFTY", prereg.ResearchConfig(symbol="BANKNIFTY"), True)
    p = {"sessions_before": 2, "entry": "10:00", "short_em": .6, "wing_em": .4}
    t = prereg.premium_sell(D, p)
    assert len(t) > 3 and (t.cost > 0).all() and (t.net < t.gross).all()
    assert (t.net >= -1e4 - 500).all()                          # never loses much more than the most at risk (plus charges)
    D.snaps = D.snaps.assign(bid=0.0)                           # no usable quotes
    assert prereg.premium_sell(D, p).empty


def test_trades_crossing_a_period_boundary_belong_to_neither():
    t = prereg._finish([{"day": pd.Timestamp("2026-01-05"), "end": pd.Timestamp("2026-01-07"), "gross": 1.0, "cost": 0.1},
                        {"day": pd.Timestamp("2026-01-02"), "end": pd.Timestamp("2026-01-02"), "gross": 1.0, "cost": 0.1}])
    assert len(prereg._slice(t, "2026-01-01", "2026-01-06")) == 1

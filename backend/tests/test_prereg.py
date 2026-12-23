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
        assert len(regs) == len(prereg.CATALOG) + 1            # every catalogue idea plus the lookback-10 variant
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


def test_gfdl_files_import_and_price_from_last_trades(tmp_path):
    """GFDL-style daily zips in month folders: one ticker per contract, day-first dates, no bid or ask."""
    import zipfile
    from alpha_lab.data.importer import import_options
    from alpha_lab.data.store import load_snapshots, save_bars
    bars, snaps = synthetic.simulate(symbols=("NIFTY", "BANKNIFTY"), sessions=120, seed=11)
    snaps = snaps.assign(symbol="NIFTY")                      # the simulated chain belongs to the first symbol
    first = bars[bars.symbol == "BANKNIFTY"].assign(symbol="NIFTY") if "NIFTY" not in set(snaps.symbol) else None
    S = make_session(f"sqlite:///{tmp_path}/g.db")
    with S() as s:
        save_bars(s, bars[bars.symbol == snaps.symbol.iloc[0]] if first is None else first)
    t = snaps.ts - pd.Timedelta(seconds=1)                     # GFDL stamps a minute bar at its last second
    tick = ("NIFTY" + pd.to_datetime(snaps.expiry).dt.strftime("%d%b%y").str.upper()
            + snaps.strike.astype(int).astype(str) + snaps.right + ".NFO")
    gfdl = pd.DataFrame({"Ticker": tick, "Date": t.dt.strftime("%d/%m/%Y"), "Time": t.dt.strftime("%H:%M:%S"),
                         "Open": snaps.ltp, "High": snaps.ltp, "Low": snaps.ltp, "Close": snaps.ltp,
                         "Volume": snaps.volume, "Open Interest": snaps.oi})
    other = gfdl.head(50).assign(Ticker=lambda d: d.Ticker.str.replace("NIFTY", "BANKNIFTY", n=1))
    gfdl = pd.concat([gfdl, other])
    for day, g in gfdl.groupby("Date"):
        d = pd.to_datetime(day, dayfirst=True)
        folder = tmp_path / "2025" / d.strftime("%b_%Y").upper()
        folder.mkdir(parents=True, exist_ok=True)
        name = f"GFDLNFO_OPTIONS_{d:%d%m%Y}"
        with zipfile.ZipFile(folder / f"{name}.zip", "w") as z:
            z.writestr(f"{name}.csv", g.to_csv(index=False))
    with S() as s:
        import_options(s, tmp_path / "2025", "NIFTY", log=lambda *_: None)
        got = load_snapshots(s, "NIFTY")
        assert len(got) and got.bid.isna().all() and set(got.right) == {"CE", "PE"}
        # Day-first: every stored expiry is a real expiry of the simulated chain, never a swapped day and month.
        assert set(pd.to_datetime(got.expiry).dt.date) <= set(pd.to_datetime(snaps.expiry).dt.date)
        assert (got.ts.dt.minute % 5 == 0).all()
        D = prereg.load_data(s, "NIFTY", prereg.ResearchConfig(symbol="NIFTY"), True)
    t = prereg.premium_sell(D, {"sessions_before": 2, "entry": "10:00", "short_em": .6, "wing_em": .4})
    assert len(t) >= 2 and t.assumed_spread.all() and (t.cost > 0).all()


def test_condor_diagnostics_add_up_and_never_use_the_holdout(S):
    with S() as s:
        prereg.register(s, "BANKNIFTY", "premium_sell", {"sessions_before": 2, "entry": "10:00", "short_em": .6, "wing_em": .4})
        d = prereg.condor_diagnostics(s, "BANKNIFTY")
        r = s.scalar(select(Registration).where(Registration.symbol == "BANKNIFTY", Registration.key == "premium_sell").order_by(Registration.id))
    assert d["trades"] > 3
    th = d["theta"]
    assert th["premium"] - th["payout"] == pytest.approx(th["gross"], rel=1e-6)
    assert th["gross"] - th["costs"] == pytest.approx(th["net"], rel=1e-6)
    assert all(x["theta_day"] > 0 for x in d["per_trade"] if x["theta_day"] is not None)    # a short condor gains from time
    nets = [c["net_rs"] for c in d["costs"]]
    assert nets[0] > nets[1] > nets[2]                                                          # wider spreads cost more
    ho = r.periods["holdout"]
    assert not any(ho[0] <= x["entry"][:10] <= ho[1] for x in d["per_trade"])
    assert sum(v["trades"] for v in d["ratio"].values()) == d["trades"]
    assert "Is theta paying?" in prereg.format_diagnostics(d)


def test_high_iv_condor_is_never_judged_on_its_discovery_sample(S):
    with S() as s:
        r = prereg.register(s, "NIFTY", "premium_sell_high_iv")
        p = r.periods
    today = str(prereg.now_ist().date())
    assert p["development"] == ["2022-01-01", "2024-09-30"] and p["holdout"] == ["2024-10-03", "2025-03-31"]
    assert p["excluded"] == ["2025-04-01", today] and p["forward_from"] > today
    assert r.params["iv_min"] == .18 and "Black-76" in r.params["iv_definition"]


def test_iv_filter_episodes_and_settlement_from_options(S):
    with S() as s:
        D = prereg.load_data(s, "BANKNIFTY", prereg.ResearchConfig(symbol="BANKNIFTY"), True)
    base = {"sessions_before": 2, "entry": "10:00", "short_em": .6, "wing_em": .4}
    allt = prereg.premium_sell(D, base)
    cut = float(allt.iv_entry.median())
    hi = prereg.premium_sell(D, {**base, "iv_min": cut})
    assert 0 < len(hi) < len(allt) and (hi.iv_entry >= cut).all()
    assert any("below" in k for k in hi.attrs["skipped"])
    assert (np.diff(hi.episode) >= 0).all() and hi.episode.iloc[0] == 1
    D.spot = D.spot.iloc[0:0]                                   # no index prices: settle from put-call parity instead
    par = prereg.premium_sell(D, base)
    m = allt.merge(par, on="day", suffixes=("", "_p"))
    err = abs(m.settle_p / m.settle - 1)
    assert len(m) > 3 and err.median() < .001 and err.max() < .01


def test_episodes_count_once_in_the_significance_test():
    days = pd.bdate_range("2024-01-01", periods=12)
    t = prereg._finish([{"day": d, "end": d, "gross": 10.0 + (i % 3), "cost": 1.0} for i, d in enumerate(days)])
    t["episode"] = np.repeat([1, 2, 3], 4)
    cfg = prereg.ResearchConfig(symbol="NIFTY")
    s = prereg._summary(t, days.to_numpy(), cfg, 5.0)
    assert s["days"] == 3 and len(s["episodes"]) == 3
    g = prereg._gates(s, .01, cfg)
    assert g["episodes"][0] is False and "at least 4" in g["episodes"][1]
    assert s["worst_3"] is not None and s["drawdown"] <= 0


def test_bhavcopy_both_formats_import_and_trade_at_the_close(tmp_path):
    import zipfile
    from alpha_lab.data.importer import import_bhavcopy
    from alpha_lab.data.store import load_snapshots, save_bars, save_snapshots
    bars, snaps = synthetic.simulate(symbols=("NIFTY", "BANKNIFTY"), sessions=160, seed=13)
    snaps = snaps.assign(symbol="NIFTY")
    close = snaps[snaps.ts == snaps.groupby(snaps.ts.dt.normalize()).ts.transform("max")]
    days = sorted(close.ts.dt.normalize().unique())
    S = make_session(f"sqlite:///{tmp_path}/b.db")
    with S() as s:
        save_bars(s, bars[bars.symbol == "NIFTY"])
        save_snapshots(s, snaps[snaps.ts.dt.normalize() == days[0]].assign(source="kite"))     # a day with intraday quotes already
    for i, d in enumerate(days):
        g = close[close.ts.dt.normalize() == d]
        g = pd.concat([g, g.head(4).assign(volume=0)])                                     # untraded rows must be dropped
        exp = pd.to_datetime(g.expiry)
        if i % 2:   # UDiFF
            df = pd.DataFrame({"TradDt": d.strftime("%Y-%m-%d"), "FinInstrmTp": "IDO", "TckrSymb": "NIFTY", "XpryDt": exp.dt.strftime("%Y-%m-%d"),
                               "StrkPric": g.strike, "OptnTp": g.right, "ClsPric": g.ltp, "OpnIntrst": g.oi, "TtlTradgVol": g.volume})
            name = f"BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv"
        else:       # old format, upper-case months
            df = pd.DataFrame({"INSTRUMENT": "OPTIDX", "SYMBOL": "NIFTY", "EXPIRY_DT": exp.dt.strftime("%d-%b-%Y").str.upper(),
                               "STRIKE_PR": g.strike, "OPTION_TYP": g.right, "CLOSE": g.ltp, "OPEN_INT": g.oi, "CONTRACTS": g.volume,
                               "TIMESTAMP": d.strftime("%d-%b-%Y").upper()})
            name = f"fo{d:%d%b%Y}bhav.csv".upper().replace("BHAV.CSV", "bhav.csv")
        folder = tmp_path / "nse" / f"{d:%Y}"
        folder.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(folder / f"{name}.zip", "w") as z:
            z.writestr(name, df.to_csv(index=False))
    with S() as s:
        out = import_bhavcopy(s, tmp_path / "nse", "NIFTY", log=lambda *_: None)
        got = load_snapshots(s, "NIFTY")
        assert out["days"] == len(days) - 1 and out["skipped"] == 1
        b = got[got.ts.dt.normalize() != days[0]]
        assert (b.ts.dt.strftime("%H:%M") == "15:30").all() and (b.volume > 0).all()
        D = prereg.load_data(s, "NIFTY", prereg.ResearchConfig(symbol="NIFTY"), True)
    D.spot = D.spot.iloc[0:0]
    t = prereg.premium_sell(D, {"sessions_before": 2, "entry": "15:25", "short_em": .6, "wing_em": .4})
    assert len(t) >= 2 and (t.entry_ts.dt.strftime("%H:%M") == "15:30").all() and t.assumed_spread.all()


def test_close_version_is_registered_with_its_own_unseen_dates(S):
    with S() as s:
        r = prereg.register(s, "NIFTY", "premium_sell_high_iv_close")
    assert r.periods["development"] == ["2016-01-01", "2023-12-31"] and r.periods["excluded"][0] == "2025-04-01"
    assert r.params["entry"] == "15:25" and r.params["iv_min"] == .18


def test_unconditional_close_condor_has_no_volatility_filter(S):
    with S() as s:
        r = prereg.register(s, "NIFTY", "premium_sell_close")
    assert "iv_min" not in r.params and r.params["entry"] == "15:25"
    assert r.periods["development"] == ["2016-01-01", "2023-12-31"] and r.periods["excluded"][0] == "2025-04-01"


def test_nifty_lot_sizes_follow_the_contracts_expiry():
    from datetime import date
    from alpha_lab import costs
    lot = lambda d: costs.lot_size_for_expiry("NIFTY", date.fromisoformat(d))
    assert [lot(d) for d in ("2019-06-27", "2021-07-22", "2021-07-29", "2024-04-25", "2024-05-02", "2024-12-26", "2025-01-02",
                             "2025-12-30", "2026-01-06")] == [75, 75, 50, 50, 25, 25, 75, 75, 65]
    b = costs.option_order_breakdown(30.0, 75, "SELL", date(2019, 6, 1))
    assert b["stt"] == pytest.approx(30 * 75 * .0005) and b["stamp"] == 0 and b["brokerage"] == 20
    assert sum(b.values()) == pytest.approx(costs.option_order_cost(30.0, 75, "SELL", date(2019, 6, 1)))


def test_condor_costs_are_itemised_and_larger_orders_only_cut_brokerage(S):
    with S() as s:
        prereg.register(s, "BANKNIFTY", "premium_sell", {"sessions_before": 2, "entry": "10:00", "short_em": .6, "wing_em": .4})
        out = prereg.run(s, "BANKNIFTY")
    r = next(x for x in out["registrations"] if x["key"] == "premium_sell" and x["params"]["short_em"] == .6)
    d = r["result"]["development"]
    c = d["costs_rs"]
    assert c["brokerage"] == pytest.approx(80) and c["gst_on_brokerage"] == pytest.approx(14.4)
    assert c["total"] == pytest.approx(sum(c[k] for k in prereg.COST_ITEMS if k in c))
    lots = d["lots"]
    assert lots[0]["net"] == pytest.approx(d["net"]) and lots[0]["net"] < lots[1]["net"] < lots[2]["net"]
    assert lots[2]["cost"] > 0                                                   # spread and statutory charges remain
    assert "Lots per order" in prereg.format_report(out)


def test_bhavcopy_import_keeps_the_monthly_expiries(tmp_path):
    import zipfile
    from alpha_lab.data.importer import import_bhavcopy
    from alpha_lab.data.store import load_snapshots
    exps = ["2026-01-08", "2026-01-15", "2026-01-22", "2026-01-29", "2026-02-26", "2026-03-26"]
    rows = []
    for e in exps:
        for k in (24800, 25000, 25200):
            for r, px in (("CE", 260 - (k - 25000) / 4), ("PE", 260 + (k - 25000) / 4)):
                rows.append({"TradDt": "2026-01-05", "FinInstrmTp": "IDO", "TckrSymb": "NIFTY", "XpryDt": e, "StrkPric": k, "OptnTp": r,
                             "ClsPric": px, "OpnIntrst": 10, "TtlTradgVol": 5})
    name = "BhavCopy_NSE_FO_0_0_0_20260105_F_0000.csv"
    with zipfile.ZipFile(tmp_path / f"{name}.zip", "w") as z:
        z.writestr(name, pd.DataFrame(rows).to_csv(index=False))
    S2 = make_session(f"sqlite:///{tmp_path}/m.db")
    with S2() as s:
        import_bhavcopy(s, tmp_path, "NIFTY", log=lambda *_: None)
        kept = sorted({str(x) for x in load_snapshots(s, "NIFTY").expiry})
    assert kept == ["2026-01-08", "2026-01-15", "2026-01-29", "2026-02-26"]      # two nearest and two monthly


def test_put_spreads_respect_their_limits(S):
    with S() as s:
        D = prereg.load_data(s, "BANKNIFTY", prereg.ResearchConfig(symbol="BANKNIFTY"), True)
    t = prereg.put_spread(D, {"cycle": "monthly", "entry": "10:00", "short_em": .25, "wing_em": .2})
    assert len(t) > 3
    assert (t.short_put > t.long_put).all() and (t.short_put < t.fwd).all()
    assert (t.payout >= 0).all() and (t.payout <= t.width + 1e-9).all()
    assert (t.net >= -1e4 - t.cost - 1e-6).all() and (t.cost > 0).all()        # never worse than a full loss plus its costs
    assert (t.brokerage_rs == 40).all()                                         # two orders, not four
    assert (pd.DatetimeIndex(t.end) > pd.DatetimeIndex(t.day)).all()
    with S() as s:
        r = prereg.register(s, "NIFTY", "put_spread_weekly")
        m = prereg.register(s, "NIFTY", "put_spread_monthly")
    assert r.params["cycle"] == "weekly" and r.periods["development"][0] == "2019-03-01"
    assert m.params["cycle"] == "monthly" and m.periods["holdout"] == ["2024-01-03", "2025-03-31"]


def test_stability_periods_cover_history_with_only_option_prices():
    idx = pd.date_range("2025-01-06 09:15", periods=3, freq="5min")
    snaps = pd.DataFrame({"ts": pd.to_datetime(["2019-03-04 15:30", "2019-03-05 15:30", "2025-01-06 15:30"])})
    D = prereg.Data("NIFTY", pd.DataFrame({"close": 1.0}, index=idx), pd.DataFrame(), snaps, 0.0, 1.0)
    days = pd.DatetimeIndex(prereg.trading_days(D)).strftime("%Y-%m-%d").tolist()
    assert days == ["2019-03-04", "2019-03-05", "2025-01-06"]
    sess = pd.date_range("2019-03-01", "2019-09-01", freq="B")
    t = prereg._finish([{"day": d, "end": d, "gross": 5.0, "cost": 1.0} for d in sess[::10]])
    sess = sess.to_numpy()
    s = prereg._summary(t, sess, prereg.ResearchConfig(symbol="NIFTY"), 1.0)
    assert s["blocks_positive"] >= 4


def test_put_spread_splits_into_market_exposure_and_the_rest(S, monkeypatch):
    d0 = prereg.CATALOG["put_spread_monthly"]
    monkeypatch.setitem(prereg.CATALOG, "ps_test", prereg.Definition("ps_test", "test", "test", "options", "bps", {
        "cycle": "monthly", "entry": "10:00", "short_em": .25, "wing_em": .2}, prereg.put_spread, 300.0))
    with S() as s:
        prereg.register(s, "BANKNIFTY", "ps_test")
        d = prereg.spread_benchmark(s, "BANKNIFTY", "ps_test")
    assert d["trades"] >= 5 and d["delta"] > 0 and d["delta_1pct"] > 0           # a short put spread gains when the index rises
    assert d["gross"]["mean"] == pytest.approx(d["market"]["mean"] + d["excess"]["mean"], abs=1e-6)
    assert d["regression"]["per_pct"] > 0
    assert sum(x["trades"] for x in d["by_move"]) == d["trades"]
    assert "Beyond the market" in prereg.format_benchmark(d)
    with pytest.raises(ValueError):
        with S() as s:
            prereg.spread_benchmark(s, "BANKNIFTY", "premium_sell")
    assert d0.fn is prereg.put_spread


def _minute_walk(days=60, seed=3, trend=0.0):
    rng = np.random.default_rng(seed)
    out = []
    for d in pd.bdate_range("2026-03-02", periods=days):
        idx = pd.date_range(d + pd.Timedelta(hours=9, minutes=15), periods=375, freq="1min")
        drift = np.where((np.arange(375) // 40) % 2 == 0, trend, -trend)       # alternating legs
        c = 23000 * np.exp(np.cumsum(rng.normal(drift, 3e-4, 375)))
        o = np.r_[c[0], c[:-1]]
        out.append(pd.DataFrame({"open": o, "high": np.maximum(o, c) * (1 + 1e-4), "low": np.minimum(o, c) * (1 - 1e-4), "close": c,
                                 "volume": 100.0, "oi": np.nan, "expiry": pd.Timestamp("2026-12-29").date(), "source": "t"}, index=idx))
    return pd.concat(out)


def test_angle_rule_trades_one_position_without_look_ahead():
    m = _minute_walk(trend=2.5e-4)
    D = prereg.Data("NIFTY", pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), 0.0, 1.0, m, "FUT1")
    p = prereg.CATALOG["angle_momentum"].params
    t = prereg.angle_momentum(D, p)
    assert len(t) > 10 and (t.cost > 0).all() and set(t.position) <= {1, -1}
    assert (t.entry_ts.dt.time >= pd.Timestamp("09:33").time()).all()
    assert (pd.DatetimeIndex(t.entry_ts)[1:] > pd.DatetimeIndex(t.exit_ts)[:-1]).all()        # one position at a time
    assert (t.day == t.end).all()                                                            # flat by the session's end
    assert (abs(t.angle) >= p["angle"]).all()
    # Changing prices after a trade's entry cannot change that trade's decision.
    cut = t.entry_ts.iloc[len(t) // 2]
    m2 = m.copy()
    m2.loc[m2.index > cut, ["open", "high", "low", "close"]] *= 0.97
    t2 = prereg.angle_momentum(prereg.Data("NIFTY", pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), 0.0, 1.0, m2, "FUT1"), p)
    before = lambda x: x[x.entry_ts <= cut][["entry_ts", "position", "angle"]].reset_index(drop=True)
    pd.testing.assert_frame_equal(before(t), before(t2))
    b = prereg.three_minute(m)
    assert (b.index.minute % 3 == 0).all() and b.index.min().time() == pd.Timestamp("09:15").time()


def test_angle_rule_finds_a_planted_trend_and_nothing_in_noise():
    p = prereg.CATALOG["angle_momentum"].params
    D = lambda m: prereg.Data("NIFTY", pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), 0.0, 1.0, m, "FUT1")
    trend = prereg.angle_momentum(D(_minute_walk(days=120, seed=5, trend=2.5e-4)), p)
    noise = prereg.angle_momentum(D(_minute_walk(days=120, seed=5, trend=0.0)), p)
    assert trend.gross.mean() > 5 and trend.gross.mean() > noise.gross.mean()
    assert abs(noise.gross.mean()) < 6


def test_one_minute_bars_import_without_being_resampled(tmp_path):
    from alpha_lab.data.importer import import_bars
    from alpha_lab.data.store import load_bars
    m = _minute_walk(days=2)
    m.reset_index(names="timestamp")[["timestamp", "open", "high", "low", "close", "volume"]].to_csv(tmp_path / "n.csv", index=False)
    S2 = make_session(f"sqlite:///{tmp_path}/o.db")
    with S2() as s:
        import_bars(s, tmp_path / "n.csv", "NIFTY", "SPT1", log=lambda *_: None)
        got = load_bars(s, "NIFTY", "SPT1")
        assert len(got) == 2 * 375 and load_bars(s, "NIFTY", "SPOT").empty


def test_changed_settings_make_a_new_registration_with_the_reason_kept(S):
    with S() as s:
        a = prereg.register(s, "BANKNIFTY", "angle_momentum")
        b = prereg.register(s, "BANKNIFTY", "angle_momentum", {"angle": 45.0}, note="the angle the strategy was meant to use")
        assert a.id != b.id and b.params["angle"] == 45.0 and b.params["swing"] == a.params["swing"]
        assert '"angle": 45.0' in b.reason and "meant to use" in b.reason and "changed settings" not in a.reason


def _option_bars_from(m, expiry="2026-12-29", step=50, width=6):
    """Simple option prices from a 1-minute path: intrinsic value plus a time value that fades through the day."""
    rows = []
    for d, g in m.groupby(m.index.normalize()):
        k0 = round(g.close.iloc[0] / step) * step
        frac = np.linspace(1, .6, len(g))
        for k in k0 + step * np.arange(-width, width + 1):
            for right in ("CE", "PE"):
                val = lambda x: np.maximum(x - k, 0) if right == "CE" else np.maximum(k - x, 0)
                tv = 60 * frac * np.exp(-((g.close.to_numpy() - k) / 300) ** 2)
                o, c = val(g.open.to_numpy()) + tv, val(g.close.to_numpy()) + tv
                hi = np.maximum(val(g.high.to_numpy()), val(g.low.to_numpy())) + tv
                lo = np.minimum(val(g.high.to_numpy()), val(g.low.to_numpy())) + tv
                rows.append(pd.DataFrame({"ts": g.index, "expiry": pd.Timestamp(expiry).date(), "strike": float(k), "right": right,
                                          "open": o, "high": np.maximum.reduce([hi, o, c]), "low": np.minimum.reduce([lo, o, c]), "close": c}))
    return pd.concat(rows, ignore_index=True)


def test_angle_option_exits_at_the_target_or_stop_one_trade_at_a_time():
    m = _minute_walk(days=40, seed=9, trend=2.5e-4)
    D = prereg.Data("NIFTY", pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), 0.0, 1.0, m, "FUT1", _option_bars_from(m))
    p = prereg.CATALOG["angle_option"].params
    t = prereg.angle_option(D, {**p, "angle": 30.0})
    assert len(t) > 5 and set(t.why) <= {"target", "stop", "session end"}
    tq = t[t.why == "target"]
    sq = t[t.why == "stop"]
    assert (abs(tq.premium_out - tq.premium_in - 20) < 1e-6).all() or (tq.premium_out - tq.premium_in >= 20).all()
    assert (sq.premium_out - sq.premium_in <= -20 + 1e-6).all()
    assert (t.right == np.where(t.position == 1, "CE", "PE")).all()
    assert (pd.DatetimeIndex(t.entry_ts)[1:] > pd.DatetimeIndex(t.exit_ts)[:-1]).all()
    assert (t.brokerage_rs == 40).all() and (t.cost > 0).all() and (t.net < t.gross).all()
    assert (pd.DatetimeIndex(t.exit_ts).time < pd.Timestamp("15:15").time()).all()


def test_gfdl_minute_option_bars_import_nearest_expiry_near_the_money(tmp_path):
    import zipfile
    from alpha_lab.data.importer import import_option_bars
    from alpha_lab.data.store import load_option_bars
    m = _minute_walk(days=1, seed=4)
    ob = pd.concat([_option_bars_from(m, "2026-03-03"), _option_bars_from(m, "2026-03-10")])
    ob = ob[ob.strike.isin(ob.strike.unique()[::1])]
    t = ob.ts + pd.Timedelta(seconds=59)
    tick = "NIFTY" + pd.to_datetime(ob.expiry).dt.strftime("%d%b%y").str.upper() + ob.strike.astype(int).astype(str) + ob.right + ".NFO"
    g = pd.DataFrame({"Ticker": tick, "Date": t.dt.strftime("%d/%m/%Y"), "Time": t.dt.strftime("%H:%M:%S"), "Open": ob.open.round(2),
                      "High": ob.high.round(2), "Low": ob.low.round(2), "Close": ob.close.round(2), "Volume": 10, "Open Interest": 5})
    with zipfile.ZipFile(tmp_path / "GFDLNFO_OPTIONS_02032026.zip", "w") as z:
        z.writestr("GFDLNFO_OPTIONS_02032026.csv", g.to_csv(index=False))
    S2 = make_session(f"sqlite:///{tmp_path}/ob.db")
    with S2() as s:
        import_option_bars(s, tmp_path, "NIFTY", width=.01, log=lambda *_: None)
        got = load_option_bars(s, "NIFTY")
    assert set(got.expiry.astype(str)) == {"2026-03-03"}                          # nearest expiry only
    assert (got.ts.dt.second == 0).all() and got.ts.min().time() == pd.Timestamp("09:15").time()
    assert got.strike.nunique() < ob.strike.nunique()                              # only near the money


def test_bought_option_costs_are_reported_in_rupees():
    m = _minute_walk(days=30, seed=9, trend=2.5e-4)
    D = prereg.Data("NIFTY", pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), 0.0, 1.0, m, "FUT1", _option_bars_from(m))
    t = prereg.angle_option(D, {**prereg.CATALOG["angle_option"].params, "angle": 30.0})
    c = prereg._cost_items(t)
    assert "total_bps" not in c and c["brokerage"] == pytest.approx(40) and c["total"] > 47
    sess = pd.DatetimeIndex(t.day.unique()).to_numpy()
    lots = prereg._lots(t, sess, prereg.ResearchConfig(symbol="NIFTY"), 200.0)
    assert lots[1]["net"] - lots[0]["net"] == pytest.approx(47.2 * .8, rel=1e-6)     # 4/5 of brokerage and its GST saved


@pytest.mark.parametrize("key", ["gap_option", "trend_option", "podcast_put_option", "podcast_call_option"])
def test_every_signal_trades_options_with_the_fixed_exits(key):
    m = _minute_walk(days=90, seed=12, trend=0.0 if key == "podcast_call_option" else 2e-4)
    if key == "podcast_call_option":                                   # quiet days with sudden rallies: the call setup's case
        for i in (20, 35, 50, 65, 80):
            d = m.index.normalize().unique()[i]
            for h in (11, 13):
                sel = (m.index >= d + pd.Timedelta(hours=h)) & (m.index.normalize() == d)
                m.loc[sel, ["open", "high", "low", "close"]] *= 1.004
    D = prereg.Data("NIFTY", pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), 0.0, 1.0, m, "FUT1", _option_bars_from(m))
    p = prereg.CATALOG[key].params
    t = prereg.signal_option(D, p)
    sig = prereg.SIGNALS[p["signal"]](m, p)
    assert len(sig) and set(sig.side) <= {1, -1}
    if key == "podcast_call_option":
        assert (sig.side == 1).all()
    if key == "podcast_put_option":
        assert (sig.side == -1).all() and (pd.DatetimeIndex(sig.entry_ts).time > pd.Timestamp("09:20").time()).all()
    if len(t):
        assert set(t.why) <= {"target", "stop", "session end"}
        assert (t[t.why == "target"].premium_out - t[t.why == "target"].premium_in >= 30 - 1e-6).all()
        assert (t[t.why == "stop"].premium_out - t[t.why == "stop"].premium_in <= -15 + 1e-6).all()
        assert (pd.DatetimeIndex(t.entry_ts)[1:] > pd.DatetimeIndex(t.exit_ts)[:-1]).all()


def test_daily_signals_use_no_future_prices():
    m = _minute_walk(days=60, seed=2, trend=1e-4)
    p = {**prereg.CATALOG["trend_option"].params}
    a = prereg.trend_signals(m, p)
    cut = a.entry_ts.iloc[len(a) // 2]
    m2 = m.copy()
    m2.loc[m2.index >= cut, ["open", "high", "low", "close"]] *= 1.05
    b = prereg.trend_signals(m2, p)
    before = lambda x: x[x.entry_ts <= cut][["entry_ts", "side"]].reset_index(drop=True)
    pd.testing.assert_frame_equal(before(a), before(b))

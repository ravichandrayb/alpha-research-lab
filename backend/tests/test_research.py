from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alpha_lab import costs
from alpha_lab.config import ResearchConfig
from alpha_lab.discovery.states import fit_states, predict_states
from alpha_lab.features import engine
from alpha_lab.strategy.rules import forward_returns, freeze, mask, take_trades
from alpha_lab.validation.splits import check_disjoint, main_split, purged_kfold, sessions_of, walk_forward
from alpha_lab.validation.stats import benjamini_hochberg, daily_t


def test_no_feature_uses_the_future(market):
    _, ds, f = market
    assert engine.audit_lookahead(ds, f, points=10)["leaking"] == {}
    assert f.shape[1] > 130


def test_audit_catches_a_planted_leak(market, monkeypatch):
    _, ds, _ = market
    real = engine.compute
    def leaky(d):
        out = real(d)
        out["price_leak"] = d.fut.close.shift(-1) / d.fut.close          # tomorrow's price
        out["price_centred"] = d.fut.close.rolling(5, center=True).mean()
        return out
    monkeypatch.setattr(engine, "compute", leaky)
    assert set(engine.audit_lookahead(ds, leaky(ds), points=6)["leaking"]) == {"price_leak", "price_centred"}


def test_all_modules_produce_features(market):
    assert {engine.module_of(c) for c in market[2]} == set(engine.MODULES)


@pytest.mark.parametrize("kind,k", [("K-means", 4), ("Gaussian mixture", 3), ("Hidden Markov", 3)])
def test_market_states_do_not_change_when_later_bars_arrive(market, kind, k):
    f = market[2]
    model = fit_states(kind, k, f.iloc[:6000], 0)
    full = predict_states(model, f)
    for cut in (4000, 5111, 7777):
        assert (predict_states(model, f.iloc[:cut]) == full[:cut]).all()


def frame(times, opens):
    return pd.DataFrame({"open": opens}, index=pd.DatetimeIndex(times))


def test_entry_is_the_next_open_and_never_overnight():
    t = list(pd.date_range("2026-01-05 15:10", periods=4, freq="5min")) + list(pd.date_range("2026-01-06 09:15", periods=3, freq="5min"))
    r = forward_returns(frame(t, [100, 101, 102, 103, 200, 201, 202]), 1)
    assert r[0] == pytest.approx(np.log(102 / 101)) and r[1] == pytest.approx(np.log(103 / 102))
    assert np.isnan(r[2]) and np.isnan(r[3]) and r[4] == pytest.approx(np.log(202 / 201))


def test_missing_bar_blocks_a_trade():
    t = pd.to_datetime(["2026-01-05 10:00", "2026-01-05 10:05", "2026-01-05 10:15", "2026-01-05 10:20"])
    assert np.isnan(forward_returns(frame(t, [1, 2, 3, 4]), 1)[:2]).all()


def test_only_one_position_at_a_time():
    assert take_trades(np.ones(20, bool), np.zeros(20), 3).tolist() == [0, 4, 8, 12, 16]


def test_thresholds_come_from_training_data_only():
    f = pd.DataFrame({"x": np.r_[np.arange(100.), np.arange(1000., 1100)]})
    rule = freeze({"terms": [{"f": "x", "lo": .8, "hi": 1.0}]}, f.iloc[:100])
    assert rule["terms"][0]["above"] == pytest.approx(79.2) and mask(rule, f).sum() == 120


def test_splits_never_touch():
    idx = pd.DatetimeIndex(np.repeat(pd.bdate_range("2025-01-01", periods=400), 2))
    cal = sessions_of(idx)
    sp = main_split(idx, .5, .3, 1, 30)
    assert sp.discovery[-1] < sp.validation[0] and sp.validation[-1] < sp.holdout[0]
    for tr, te in list(purged_kfold(sp.discovery, 5, 1)) + list(walk_forward(sp.discovery, sp.validation, 5, 1)):
        assert check_disjoint(tr, te, 1, cal) and len(tr)
    for tr, te in walk_forward(sp.discovery, sp.validation, 5, 1):
        assert tr.max() < te.min()
    assert not check_disjoint(cal[:10], cal[10:20], 1, cal)


def test_benjamini_hochberg_known_values():
    assert np.allclose(benjamini_hochberg([.01, .04, .03, .5]), [.04, .16 / 3, .16 / 3, .5])
    assert np.allclose(benjamini_hochberg([.01], total=100), [1.0])


def test_day_clusters_stop_repeated_signals_from_faking_significance():
    rng = np.random.default_rng(0)
    day, move = np.repeat(np.arange(50), 20), np.repeat(rng.normal(.2, 1, 50), 20)
    naive = move.mean() / (move.std() / np.sqrt(len(move)))
    assert abs(daily_t(move, day)[1]) < abs(naive) / 3


def test_costs_match_published_example():
    # One Nifty lot at 25,050: STT on the sell side is Rs 814.13 from April 2026, Rs 325.65 before.
    qty = 65
    diff = costs.futures_round_trip(25050, qty, date(2026, 4, 1)) - costs.futures_round_trip(25050, qty, date(2026, 3, 31))
    assert diff == pytest.approx(814.125 - 325.65, abs=.01)
    assert costs.lot_size("BANKNIFTY", date(2026, 12, 21)) == 30


@pytest.mark.parametrize("bad", [{"horizons": [0]}, {"discovery_frac": .7, "validation_frac": .3}, {"typo": 1}, {"embargo_sessions": 0}])
def test_bad_settings_are_refused(bad):
    with pytest.raises(ValueError):
        ResearchConfig.from_dict(bad)


def test_no_order_placement_anywhere_in_the_code():
    root = Path(__file__).parent.parent / "alpha_lab"
    text = "\n".join(p.read_text() for p in root.rglob("*.py"))
    for call in ("place_order(", "modify_order(", "place_gtt(", "place_basket"):
        assert call not in text

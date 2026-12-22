import zipfile
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from alpha_lab.data.importer import import_bars, import_options, normalise
from alpha_lab.data.kite import Collector, ReadOnlyKite
from alpha_lab.data.options import black76, implied_vol
from alpha_lab.data.store import DataError, load_bars, load_snapshots, save_bars, save_snapshots


def bar(ts, **kw):
    return {"symbol": "NIFTY", "kind": "FUT", "ts": ts, "expiry": date(2026, 1, 27), "open": 100, "high": 101, "low": 99, "close": 100.5,
            "volume": 10, "oi": 5, "source": "import", **kw}


def test_bad_bars_are_rejected_and_counted(sessions):
    df = pd.DataFrame([bar("2026-01-05 09:15"), bar("2026-01-05 09:20", high=98), bar("2026-01-05 09:25", close=0),
                       bar("2026-01-05 16:00"), bar("2026-01-05 09:32"), bar("2026-01-05 09:35", volume=-1)])
    with sessions() as s:
        r = save_bars(s, df)
        assert r["rows_out"] == 1 and len(load_bars(s, "NIFTY")) == 1
        assert r["outside_session"] == 1 and r["off_grid"] == 1 and r["negative_volume_or_oi"] == 1


def test_saving_twice_updates_instead_of_duplicating(sessions):
    with sessions() as s:
        save_bars(s, pd.DataFrame([bar("2026-01-05 09:15")]))
        save_bars(s, pd.DataFrame([bar("2026-01-05 09:15", close=100.7)]))
        got = load_bars(s, "NIFTY")
    assert len(got) == 1 and got.close.iloc[0] == 100.7


def test_utc_timestamps_become_ist(sessions):
    with sessions() as s:
        save_bars(s, pd.DataFrame([bar(pd.Timestamp("2026-01-05 03:45", tz="UTC"))]))
        assert load_bars(s, "NIFTY").index[0] == pd.Timestamp("2026-01-05 09:15")


def test_import_ticks_from_zip_uses_nearest_contract(sessions, tmp_path):
    csv = ("Timestamp,Expiry,LTP,Volume,OI\n"
           "2026-01-05 09:15:01,2026-01-27,100,10,500\n2026-01-05 09:17:00,2026-01-27,103,25,510\n2026-01-05 09:19:59,2026-01-27,101,40,505\n"
           "2026-01-05 09:20:00,2026-01-27,102,45,505\n2026-01-05 09:16:00,2026-02-24,999,1,1\n")
    with zipfile.ZipFile(tmp_path / "d.zip", "w") as z:
        z.writestr("a.csv", csv)
    with sessions() as s:
        import_bars(s, tmp_path / "d.zip", "NIFTY", volume_is_cumulative=True, log=lambda *_: None)
        b = load_bars(s, "NIFTY")
    assert b[["open", "high", "low", "close", "volume", "oi"]].iloc[0].tolist() == [100, 103, 100, 101, 40, 505]
    assert b.volume.iloc[1] == 5


def test_option_import_never_backdates_a_quote(sessions, tmp_path):
    (tmp_path / "o.csv").write_text("datetime,expiry,strike,type,ltp\n2026-01-05 09:16:30,2026-01-27,100,CE,5\n")
    with sessions() as s:
        import_options(s, tmp_path / "o.csv", "NIFTY", log=lambda *_: None)
        assert load_snapshots(s, "NIFTY").ts.iloc[0] == pd.Timestamp("2026-01-05 09:20")


def test_unknown_column_mapping_is_explained():
    with pytest.raises(DataError, match="not in the file"):
        normalise(pd.DataFrame({"a": [1]}), {"ts": "nope"})


def test_implied_vol_recovers_the_input():
    k = np.array([95., 100, 105])
    p = black76(100, k, .1, .2, np.array([False, True, True]))
    assert np.allclose(implied_vol(p, [100] * 3, k, [.1] * 3, [False, True, True]), .2, atol=1e-6)
    assert np.isnan(implied_vol([0.0], [100], [100], [.1], [True]))[0]


def test_crossed_quotes_are_rejected(sessions):
    q = {"symbol": "NIFTY", "ts": "2026-01-05 09:20", "expiry": date(2026, 1, 27), "strike": 100, "right": "CE", "ltp": 5, "bid": 6, "ask": 5,
         "iv": None, "oi": 1, "volume": 1, "source": "import"}
    with sessions() as s:
        assert save_snapshots(s, pd.DataFrame([q]))["rejected"] == 1


class FakeKite:
    """Mimics the KiteConnect calls the collector uses."""
    def instruments(self, _):
        e = "2026-01-27"
        return [{"name": "NIFTY", "instrument_type": "FUT", "expiry": e, "instrument_token": 1, "tradingsymbol": "F", "strike": 0},
                {"name": "NIFTY", "instrument_type": "CE", "expiry": e, "instrument_token": 2, "tradingsymbol": "C100", "strike": 100.0},
                {"name": "NIFTYNXT50", "instrument_type": "FUT", "expiry": e, "instrument_token": 9, "tradingsymbol": "X", "strike": 0}]

    def ltp(self, keys):
        return {keys[0]: {"instrument_token": 7, "last_price": 100.0}}

    def historical_data(self, token, a, b, interval, continuous, oi):
        return [{"date": pd.Timestamp(f"2026-01-05 09:{m}", tz="Asia/Kolkata"), "open": 100, "high": 101, "low": 99, "close": 100, "volume": 1,
                 **({"oi": 3} if oi else {})} for m in (15, 20, 25)]

    def quote(self, keys):
        return {"NFO:C100": {"last_price": 5, "oi": 10, "volume": 3, "depth": {"buy": [{"price": 4.9}], "sell": [{"price": 5.1}]}}}

    def place_order(self, *a, **k):
        raise AssertionError("an order reached the broker")


def test_collector_skips_the_bar_still_forming(sessions):
    c = Collector(ReadOnlyKite(FakeKite()), sessions, pause=0)
    now = datetime(2026, 1, 5, 9, 27)
    c.collect_bars("NIFTY", now)
    c.snapshot_chain("NIFTY", now)
    with sessions() as s:
        assert load_bars(s, "NIFTY").index[-1] == pd.Timestamp("2026-01-05 09:20")
        assert load_snapshots(s, "NIFTY").bid.iloc[0] == 4.9


def test_collector_keeps_history_of_the_previous_contract(sessions):
    with sessions() as s:
        save_bars(s, pd.DataFrame([bar("2026-01-05 09:15", expiry=date(2026, 1, 6), close=99.5)]))
    Collector(ReadOnlyKite(FakeKite()), sessions, pause=0).collect_bars("NIFTY", datetime(2026, 1, 5, 9, 27))
    with sessions() as s:
        assert load_bars(s, "NIFTY").close.iloc[0] == 99.5


@pytest.mark.parametrize("name", ["place_order", "modify_order", "cancel_order", "place_gtt", "convert_position", "set_access_token", "_client_x"])
def test_kite_wrapper_blocks_everything_but_market_data(name):
    with pytest.raises(PermissionError):
        getattr(ReadOnlyKite(FakeKite()), name)


def test_live_loop_runs_one_cycle_without_touching_orders(sessions, monkeypatch, capsys):
    from alpha_lab import cli
    from alpha_lab.data import kite
    class Names(FakeKite):
        def instruments(self, x):
            rows = [r for r in super().instruments(x) if r["name"] == "NIFTY"]
            return rows + [{**r, "name": "BANKNIFTY"} for r in rows]
    monkeypatch.setattr(kite, "connect", lambda: ReadOnlyKite(Names()))
    monkeypatch.setattr(cli, "now_ist", lambda: datetime(2026, 1, 5, 9, 30, 5))
    cli.live_loop(sessions, ["NIFTY"], once=True)
    with sessions() as s:
        assert len(load_bars(s, "NIFTY")) == 3 and len(load_bars(s, "BANKNIFTY")) == 3
    assert "failed" not in capsys.readouterr().err


def test_kite_login_saves_the_token_without_printing_it(tmp_path, monkeypatch, capsys):
    import sys, types
    from alpha_lab.data import kite
    class FakeConnect:
        def __init__(self, api_key): pass
        def login_url(self): return "https://kite.zerodha.com/connect/login?v=3&api_key=k"
        def generate_session(self, token, api_secret):
            assert token == "abc" and api_secret == "s"
            return {"access_token": "SECRET-TOKEN"}
    monkeypatch.setitem(sys.modules, "kiteconnect", types.SimpleNamespace(KiteConnect=FakeConnect))
    monkeypatch.setitem(sys.modules, "webbrowser", types.SimpleNamespace(open=lambda u: None))
    monkeypatch.setenv("KITE_API_KEY", "k"), monkeypatch.setenv("KITE_API_SECRET", "s")
    monkeypatch.setattr("builtins.input", lambda _: "https://127.0.0.1/?action=login&status=success&request_token=abc")
    env = tmp_path / ".env"
    env.write_text("KITE_API_KEY=k\n")
    kite.login(env)
    assert "KITE_ACCESS_TOKEN='SECRET-TOKEN'" in env.read_text() and "SECRET-TOKEN" not in capsys.readouterr().out
    assert oct(env.stat().st_mode)[-3:] == "600"

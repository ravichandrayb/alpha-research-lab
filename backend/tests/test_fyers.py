from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from alpha_lab.data import fyers as F
from alpha_lab.data.store import load_bars, load_snapshots

DAYS = pd.bdate_range("2025-01-01", "2025-03-31")
EXPIRIES = ["2025-01-30", "2025-02-27", "2025-03-27"]


def epoch(day, i):
    return int((pd.Timestamp(day) + pd.Timedelta(hours=9, minutes=15 + 5 * i)).tz_localize("Asia/Kolkata").timestamp())


def rows(a, b, price, oi=False, greeks=False):
    out = []
    for d in DAYS[(DAYS >= a) & (DAYS <= b)]:
        for i in range(75):
            out.append([epoch(d, i), price, price + 1, price - 1, price + .5, 100] + ([5000] if oi else []) + ([15.0] if greeks else []))
    return out


class FakeFyers:
    """Answers like FYERS' data API, and refuses everything once `limit` calls are used."""
    def __init__(self, limit=10 ** 6):
        self.limit, self.calls = limit, []

    def _use(self, name, data):
        self.calls.append((name, data))
        if len(self.calls) > self.limit:
            return {"s": "error", "code": -50, "message": "You've reached the Standard plan limit of 10 requests/day"}

    def history(self, data):
        return self._use("history", data) or {"s": "ok", "candles": rows(data["range_from"], data["range_to"], 23000)}

    def expiry_dates(self, data):
        return self._use("expiry_dates", data) or {"s": "ok", "data": {"expiry_dates": {"futures": EXPIRIES, "options": EXPIRIES}}}

    def history_underlying_symbols(self, data):
        e = date.fromisoformat(data["expiry_date"])
        tag = f"{e:%y}{e:%b}".upper()
        return self._use("contracts", data) or {"s": "ok", "data": {"contracts": {
            "futures": [f"NSE:NIFTY{tag}FUT"], "options": [f"NSE:NIFTY{tag}{k}{r}" for k in (22000, 23000, 24000, 30000) for r in ("CE", "PE")]}}}

    def fno_historical_data(self, data):
        opt = not data["symbol"].endswith("FUT")
        cols = ["timestamp", "open", "high", "low", "close", "volume", "open_interest"] + (["iv"] if opt else [])
        return self._use("fno", data) or {"s": "ok", "columns": cols, "candles": rows(data["range_from"], data["range_to"], 80 if opt else 23100, True, opt)}

    def place_order(self, *_):
        raise AssertionError("an order reached the broker")


def backfill(sessions, fake):
    return F.Backfill(F.ReadOnlyFyers(fake), sessions, log=lambda *_: None, throttle=F.Throttle(gap=0, sleep=lambda _: None))


def test_futures_are_stitched_by_contract_with_oi(sessions, monkeypatch):
    monkeypatch.setattr(F, "date", type("D", (date,), {"today": staticmethod(lambda: date(2025, 4, 15))}))
    out = backfill(sessions, FakeFyers()).run("NIFTY", date(2025, 1, 1), date(2025, 3, 31))
    with sessions() as s:
        fut, spot = load_bars(s, "NIFTY", "FUT"), load_bars(s, "NIFTY", "SPOT")
    # Days after the last expired contract belong to the live one, which Kite's collector fills in.
    assert len(spot) == len(DAYS) * 75 and len(fut) == out["futures_bars"] == len(DAYS[DAYS <= "2025-03-27"]) * 75
    assert fut.index[0] == pd.Timestamp("2025-01-01 09:15") and fut.oi.iloc[0] == 5000
    by_day = fut.groupby(fut.index.date)["expiry"].first()
    assert by_day[date(2025, 1, 30)] == date(2025, 1, 30) and by_day[date(2025, 1, 31)] == date(2025, 2, 27)


def test_a_second_run_fetches_nothing_already_stored(sessions):
    fake = FakeFyers()
    bf = backfill(sessions, fake)
    exps = [date.fromisoformat(e) for e in EXPIRIES]
    bf.futures("NIFTY", date(2025, 1, 1), date(2025, 3, 31), exps)
    n = len(fake.calls)
    bf.futures("NIFTY", date(2025, 1, 1), date(2025, 3, 31), exps)
    assert n == 6 and len(fake.calls) == n


def test_daily_limit_stops_cleanly_and_keeps_what_was_saved(sessions):
    bf = backfill(sessions, FakeFyers(limit=3))
    with pytest.raises(F.QuotaReached):
        bf.futures("NIFTY", date(2025, 1, 1), date(2025, 3, 31), [date.fromisoformat(e) for e in EXPIRIES])
    with sessions() as s:
        assert load_bars(s, "NIFTY", "FUT").index.max().date() == date(2025, 1, 30)


def test_option_quotes_are_stamped_at_candle_close_and_far_strikes_skipped(sessions):
    bf = backfill(sessions, FakeFyers())
    bf.spot("NIFTY", date(2025, 1, 1), date(2025, 1, 31))
    bf.options("NIFTY", date(2025, 1, 1), date(2025, 1, 31), [date(2025, 1, 30)], strikes=20)
    with sessions() as s:
        q = load_snapshots(s, "NIFTY")
    assert set(q.strike) == {22000, 23000, 24000}           # 30000 is far out of the money
    assert q.ts.min() == pd.Timestamp("2025-01-01 09:20") and q.iv.iloc[0] == 15.0 and q.bid.isna().all()


@pytest.mark.parametrize("name,expiry,strike", [("NSE:NIFTY25MAR23000CE", date(2025, 3, 27), 23000), ("NSE:NIFTY2531323050PE", date(2025, 3, 13), 23050),
                                                ("NSE:NIFTY25N0624500CE", date(2025, 11, 6), 24500)])
def test_strike_is_read_from_both_monthly_and_weekly_names(name, expiry, strike):
    assert F._strike(name, "NIFTY", expiry) == strike


def test_throttle_keeps_under_fifty_a_minute():
    t, waits = [0.0], []
    th = F.Throttle(per_minute=45, gap=.25, clock=lambda: t[0], sleep=lambda s: (waits.append(s), t.__setitem__(0, t[0] + s)))
    for _ in range(100):
        th.wait()
        t[0] += .3
    stamps = sorted(th.times)
    assert all(sum(1 for x in stamps if a <= x < a + 60) <= 45 for a in stamps)


@pytest.mark.parametrize("name", ["place_order", "modify_order", "cancel_order", "exit_positions", "convert_position", "place_basket_orders"])
def test_fyers_wrapper_blocks_everything_but_market_data(name):
    with pytest.raises(PermissionError):
        getattr(F.ReadOnlyFyers(FakeFyers()), name)


def test_expired_token_is_explained():
    with pytest.raises(F.DataError, match="fyers-login"):
        F._check({"s": "error", "code": -16, "message": "Could not authenticate the user"}, "x")


def test_prime_plan_is_faster_but_still_under_its_limit(monkeypatch):
    monkeypatch.setenv("FYERS_PLAN", "prime")
    assert F.Throttle().per_minute == 450
    monkeypatch.setenv("FYERS_PLAN", "gold")
    with pytest.raises(F.DataError):
        F.Throttle()


def test_expiry_lookup_never_asks_about_the_future_or_a_full_year(sessions):
    fake = FakeFyers()
    backfill(sessions, fake).expiries("NIFTY", date(2024, 12, 22), date.today() + timedelta(days=40))
    asks = [c[1] for c in fake.calls if c[0] == "expiry_dates"]
    assert len(asks) == 3
    for d in asks:
        a, b = date.fromisoformat(d["range_from"]), date.fromisoformat(d["range_to"])
        assert b < date.today() and (b - a).days <= 300


def test_a_refusal_says_what_was_sent():
    with pytest.raises(F.DataError, match="range_from"):
        F._check({"s": "error", "code": -50, "message": "Invalid input"}, "x", {"range_from": "2024-12-22"})

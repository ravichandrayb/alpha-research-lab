"""Back-history from FYERS, read-only.

Kite serves intraday candles only for contracts that are still trading, so it cannot rebuild
the past. FYERS can: its expired F&O API returns 5-minute candles, with open interest, for
contracts that have already expired (NSE from October 2018 on Prime, the last two years on
the free Standard plan). Kite stays the live collector; FYERS fills in what came before.

`ReadOnlyFyers` exposes a fixed list of data calls and refuses everything else, so no order
can be sent through it.
"""
from __future__ import annotations

import os
import time
from datetime import date, datetime, timedelta

import pandas as pd
from sqlalchemy import func, select

from ..db import Bar, OptionSnapshot
from .store import DataError, save_bars, save_snapshots

ALLOWED = frozenset({"history", "expiry_dates", "history_underlying_symbols", "fno_historical_data", "get_profile", "quotes"})
UNDERLYING = {"NIFTY": "NSE:NIFTY50-INDEX", "BANKNIFTY": "NSE:NIFTYBANK-INDEX", "FINNIFTY": "NSE:FINNIFTY-INDEX"}
STRIKE_STEP = {"NIFTY": 50, "BANKNIFTY": 100, "FINNIFTY": 50}
MAX_DAYS = 95            # FYERS allows 100 days of intraday candles per request


class QuotaReached(DataError):
    """FYERS refused more requests today. Running the same command tomorrow carries on."""


class ReadOnlyFyers:
    def __init__(self, client):
        object.__setattr__(self, "_client", client)

    def __getattr__(self, name):
        if name not in ALLOWED:
            raise PermissionError(f"'{name}' is blocked: Alpha Research Lab only reads market data.")
        return getattr(self._client, name)

    def __setattr__(self, *_):
        raise PermissionError("ReadOnlyFyers cannot be modified.")


def connect() -> ReadOnlyFyers:
    cid, token = os.environ.get("FYERS_CLIENT_ID"), os.environ.get("FYERS_ACCESS_TOKEN")
    if not cid or not token:
        raise DataError("Set FYERS_CLIENT_ID and FYERS_ACCESS_TOKEN in backend/.env, or run `fyers-login`.")
    from fyers_apiv3 import fyersModel
    return ReadOnlyFyers(fyersModel.FyersModel(client_id=cid, token=token, is_async=False, log_path=""))


PLANS = {"standard": (45, 0.25), "prime": (450, 0.12)}     # requests a minute, seconds between requests


class Throttle:
    """Stays under FYERS' limits: 5 a second and 50 a minute on Standard, 10 and 500 on Prime.
    Going over the per-minute limit more than three times blocks the account for the rest of
    the day, so both settings keep a margin. Set FYERS_PLAN=prime in .env on Prime."""

    def __init__(self, per_minute=None, gap=None, clock=time.monotonic, sleep=time.sleep):
        plan = os.environ.get("FYERS_PLAN", "standard").lower()
        if plan not in PLANS:
            raise DataError("FYERS_PLAN must be 'standard' or 'prime'")
        per_minute = per_minute or PLANS[plan][0]
        gap = PLANS[plan][1] if gap is None else gap
        self.per_minute, self.gap, self.clock, self.sleep, self.times = per_minute, gap, clock, sleep, []

    def wait(self):
        now = self.clock()
        self.times = [t for t in self.times if now - t < 60]
        if len(self.times) >= self.per_minute:
            self.sleep(60 - (now - self.times[0]) + .1)
        elif self.times and now - self.times[-1] < self.gap:
            self.sleep(self.gap - (now - self.times[-1]))
        self.times.append(self.clock())


def _check(resp: dict, what: str, sent: dict | None = None) -> dict:
    if not isinstance(resp, dict):
        raise DataError(f"FYERS returned an unexpected reply for {what}.")
    if resp.get("s") in ("ok", "no_data"):
        return resp
    msg = str(resp.get("message") or resp.get("data") or resp)
    if resp.get("code") == -429 or "limit" in msg.lower():
        raise QuotaReached(f"FYERS rate limit reached ({msg}).")
    if resp.get("code") in (-15, -16, -17, -8) or "token" in msg.lower():
        raise DataError("The FYERS access token was refused. Tokens expire daily: run `fyers-login` again.")
    detail = f" Request sent: {sent}" if sent else ""
    raise DataError(f"FYERS refused {what}: {msg}.{detail}")


def candles(resp: dict) -> pd.DataFrame:
    """Candles as a frame keyed by bar start in IST, read by column name where FYERS gives them."""
    rows = resp.get("candles") or []
    cols = resp.get("columns") or ["timestamp", "open", "high", "low", "close", "volume", "open_interest"][:len(rows[0]) if rows else 6]
    df = pd.DataFrame(rows, columns=cols)
    if df.empty:
        return df
    df = df.rename(columns={"timestamp": "ts", "open_interest": "oi", "implied_volatility": "iv"})
    df["ts"] = pd.to_datetime(df.ts, unit="s", utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    return df


class Backfill:
    def __init__(self, fyers, sessions, log=print, throttle=None, minute: bool = False):
        self.fy, self.S, self.log = fyers, sessions, log
        self.res, self.k_spot, self.k_fut = ("1", "SPT1", "FUT1") if minute else ("5", "SPOT", "FUT")
        self.throttle = throttle or Throttle()
        self.calls = 0

    def _call(self, method, what, **data):
        self.throttle.wait()
        self.calls += 1
        sent = {"date_format": "1", **data} if "range_from" in data else data
        return _check(getattr(self.fy, method)(sent), what, sent)

    # ---- spot index
    def spot(self, symbol: str, start: date, end: date) -> int:
        n, a = 0, start
        while a <= end:
            b = min(a + timedelta(days=MAX_DAYS), end)
            r = self._call("history", f"{symbol} index history", symbol=UNDERLYING[symbol], resolution=self.res,
                           range_from=a.isoformat(), range_to=b.isoformat())
            df = candles(r)
            if len(df):
                with self.S() as s:
                    n += save_bars(s, df.assign(symbol=symbol, kind=self.k_spot, expiry=None, oi=None, source="fyers"))["rows_out"]
            a = b + timedelta(days=1)
        return n

    def expiries(self, symbol: str, start: date, end: date) -> dict:
        """Expiry dates of contracts that have already expired. FYERS rejects a range that ends
        in the future or spans a full year, so ranges stop at yesterday and run 300 days at most."""
        out = {"futures": set(), "options": set()}
        a, end = start, min(end, date.today() - timedelta(days=1))
        while a <= end:
            b = min(a + timedelta(days=300), end)
            r = self._call("expiry_dates", f"{symbol} expiry dates", symbol=UNDERLYING[symbol], range_from=a.isoformat(), range_to=b.isoformat())
            d = (r.get("data") or {}).get("expiry_dates") or {}
            for k in out:
                out[k] |= {date.fromisoformat(x[:10]) for x in d.get(k) or []}
            a = b + timedelta(days=1)
        return {k: sorted(v) for k, v in out.items()}

    def contracts(self, symbol: str, expiry: date) -> dict:
        r = self._call("history_underlying_symbols", f"{symbol} {expiry} contracts", symbol=UNDERLYING[symbol], expiry_date=expiry.isoformat())
        return ((r.get("data") or {}).get("contracts")) or {}

    # ---- futures: each expired contract for the days it was the nearest one
    def futures(self, symbol: str, start: date, end: date, exps: list[date]) -> int:
        n = 0
        for prev, e in zip([None] + exps[:-1], exps):
            a, b = max(start, (prev + timedelta(days=1)) if prev else start), min(e, end)
            if a > b or self._have_futures(symbol, e, a, b):
                continue
            sym = (self.contracts(symbol, e).get("futures") or [None])[0]
            if sym is None:
                self.log(f"  {symbol} {e}: no futures contract listed")
                continue
            df = candles(self._call("fno_historical_data", sym, symbol=sym, resolution=self.res, range_from=a.isoformat(), range_to=b.isoformat(), include_oi="1"))
            df = df[df.ts.dt.date.between(a, b)] if len(df) else df
            if len(df):
                with self.S() as s:
                    n += save_bars(s, df.assign(symbol=symbol, kind=self.k_fut, expiry=e, source="fyers"))["rows_out"]
            self.log(f"  {sym}: {len(df):,} bars, {a} to {b}")
        return n

    def _have_futures(self, symbol, e, a, b) -> bool:
        with self.S() as s:
            days = s.scalar(select(func.count(func.distinct(func.date(Bar.ts)))).where(
                Bar.symbol == symbol, Bar.kind == self.k_fut, Bar.expiry == e, Bar.ts >= datetime.combine(a, datetime.min.time()),
                Bar.ts <= datetime.combine(b, datetime.max.time())))
        return bool(days) and days >= 0.8 * len(pd.bdate_range(a, b))

    # ---- options: near-the-money strikes while each expiry is one of the two nearest
    def options(self, symbol: str, start: date, end: date, exps: list[date], strikes: int) -> int:
        n = 0
        for i, e in enumerate(exps):
            a = max(start, exps[i - 2] + timedelta(days=1)) if i >= 2 else start
            b = min(e, end)
            if a > b:
                continue
            with self.S() as s:
                spot = s.execute(select(func.min(Bar.low), func.max(Bar.high)).where(
                    Bar.symbol == symbol, Bar.kind.in_(["SPOT", "FUT"]), Bar.ts >= datetime.combine(a, datetime.min.time()),
                    Bar.ts <= datetime.combine(b, datetime.max.time()))).one()
            if spot[0] is None:
                self.log(f"  {symbol} options {e}: skipped, load index bars for {a} to {b} first")
                continue
            listed = self.contracts(symbol, e).get("options") or []
            step = STRIKE_STEP[symbol]
            lo, hi = spot[0] - strikes * step, spot[1] + strikes * step
            want = [c for c in listed if lo <= _strike(c, symbol, e) <= hi]
            got = 0
            for c in want:
                right, k = c[-2:], _strike(c, symbol, e)
                if self._have_option(symbol, e, k, right):
                    continue
                df = candles(self._call("fno_historical_data", c, symbol=c, resolution="5", range_from=a.isoformat(),
                                        range_to=b.isoformat(), include_oi="1", include_greeks="1"))
                if df.empty:
                    continue
                # A candle is only known once it has closed, so it is stamped at its end.
                df = df[df.ts.dt.date.between(a, b)].assign(ts=lambda x: x.ts + pd.Timedelta(minutes=5))
                cols = {"symbol": symbol, "expiry": e, "strike": k, "right": right, "ltp": df.close, "bid": None, "ask": None,
                        "iv": df.get("iv"), "oi": df.get("oi"), "volume": df.get("volume"), "source": "fyers"}
                with self.S() as s:
                    got += save_snapshots(s, df[["ts"]].assign(**cols))["rows_out"]
            self.log(f"  {symbol} options {e}: {len(want)} contracts near the money, {got:,} quotes stored")
            n += got
        return n

    def _have_option(self, symbol, e, k, right) -> bool:
        o = OptionSnapshot
        with self.S() as s:
            return bool(s.scalar(select(func.count()).select_from(o).where(o.symbol == symbol, o.expiry == e, o.strike == k, o.right == right)))

    def run(self, symbol: str, start: date, end: date, with_options=False, strikes=10) -> dict:
        self.log(f"{symbol}: index bars")
        spot = self.spot(symbol, start, end)
        exps = self.expiries(symbol, start, end + timedelta(days=40))
        past = [e for e in exps["futures"] if e < date.today()]
        self.log(f"{symbol}: {len(past)} expired futures contracts")
        fut = self.futures(symbol, start, end, past)
        opt = self.options(symbol, start, end, [e for e in exps["options"] if e < date.today()], strikes) if with_options else 0
        return {"spot_bars": spot, "futures_bars": fut, "option_quotes": opt, "requests": self.calls}


def _strike(contract: str, symbol: str, expiry: date) -> float:
    """Strike from an expired contract name such as NSE:NIFTY25MAR23000CE or NSE:NIFTY2531323000CE."""
    body = contract.split(":", 1)[1][len(symbol):-2]
    for prefix in (f"{expiry:%y}{expiry:%b}".upper(), f"{expiry:%y}{expiry.month}{expiry:%d}", f"{expiry:%y}{'OND'[expiry.month - 10] if expiry.month >= 10 else expiry.month}{expiry:%d}"):
        if body.startswith(prefix):
            return float(body[len(prefix):])
    raise DataError(f"Cannot read the strike from {contract}")


def login(env_file) -> None:
    """Interactive FYERS sign-in. Writes the day's access token to backend/.env and never prints it."""
    import webbrowser
    from urllib.parse import parse_qs, urlparse
    from dotenv import set_key
    from fyers_apiv3 import fyersModel
    cid, secret = os.environ.get("FYERS_CLIENT_ID"), os.environ.get("FYERS_SECRET_KEY")
    uri = os.environ.get("FYERS_REDIRECT_URI", "https://trade.fyers.in/api-login/redirect-uri/index.html")
    if not cid or not secret:
        raise DataError("Set FYERS_CLIENT_ID and FYERS_SECRET_KEY in backend/.env first (from myapi.fyers.in).")
    sm = fyersModel.SessionModel(client_id=cid, secret_key=secret, redirect_uri=uri, response_type="code", grant_type="authorization_code")
    webbrowser.open(sm.generate_authcode())
    print("Sign in to FYERS in the browser window that opened.")
    pasted = input("Then paste the full address of the page it lands on: ").strip()
    code = (parse_qs(urlparse(pasted).query).get("auth_code") or [pasted])[0]
    sm.set_token(code)
    r = sm.generate_token()
    if not r.get("access_token"):
        raise DataError(f"FYERS did not issue a token: {r.get('message', 'no reason given')}")
    set_key(str(env_file), "FYERS_ACCESS_TOKEN", r["access_token"])
    os.chmod(env_file, 0o600)
    print("Saved the FYERS access token to backend/.env. It is valid until tomorrow morning.")

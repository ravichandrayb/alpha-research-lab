"""Read-only Zerodha Kite access. This module cannot place, modify or cancel an order.

`ReadOnlyKite` exposes a fixed list of market-data calls and refuses everything else, so an
order cannot be sent through it even by mistake.
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timedelta

import pandas as pd

from .store import DataError, save_bars, save_snapshots

ALLOWED = frozenset({"instruments", "historical_data", "quote", "ltp", "ohlc", "profile"})
SPOT = {"NIFTY": "NSE:NIFTY 50", "BANKNIFTY": "NSE:NIFTY BANK", "FINNIFTY": "NSE:NIFTY FIN SERVICE"}
CHUNK_DAYS = 90          # Kite caps one 5-minute request at 100 days


class ReadOnlyKite:
    def __init__(self, client):
        object.__setattr__(self, "_client", client)

    def __getattr__(self, name):
        if name not in ALLOWED:
            raise PermissionError(f"'{name}' is blocked: Alpha Research Lab only reads market data.")
        return getattr(self._client, name)

    def __setattr__(self, *_):
        raise PermissionError("ReadOnlyKite cannot be modified.")


def connect() -> ReadOnlyKite:
    key, token = os.environ.get("KITE_API_KEY"), os.environ.get("KITE_ACCESS_TOKEN")
    if not key or not token:
        raise DataError("Set KITE_API_KEY and KITE_ACCESS_TOKEN in the environment or backend/.env.")
    from kiteconnect import KiteConnect
    client = KiteConnect(api_key=key)
    client.set_access_token(token)
    return ReadOnlyKite(client)


def login(env_file) -> None:
    """Interactive Kite sign-in. Writes the day's access token to backend/.env and never prints it."""
    import webbrowser
    from urllib.parse import parse_qs, urlparse
    from dotenv import set_key
    from kiteconnect import KiteConnect
    key, secret = os.environ.get("KITE_API_KEY"), os.environ.get("KITE_API_SECRET")
    if not key or not secret:
        raise DataError("Set KITE_API_KEY and KITE_API_SECRET in backend/.env first (from developers.kite.trade).")
    kite = KiteConnect(api_key=key)
    webbrowser.open(kite.login_url())
    print("Sign in to Kite in the browser window that opened.")
    pasted = input("Then paste the full address of the page it lands on: ").strip()
    token = (parse_qs(urlparse(pasted).query).get("request_token") or [pasted])[0]
    try:
        session = kite.generate_session(token, api_secret=secret)
    except Exception as e:
        raise DataError(f"Kite did not issue a token ({type(e).__name__}). Sign in again: a request token works only once, for a few minutes.")
    set_key(str(env_file), "KITE_ACCESS_TOKEN", session["access_token"])
    os.chmod(env_file, 0o600)
    print("Saved the Kite access token to backend/.env. It is valid until about 6 am tomorrow.")


class Collector:
    def __init__(self, kite, sessions, pause: float = 0.35):
        self.kite, self.sessions, self.pause = kite, sessions, pause
        self._nfo, self._nfo_day = None, None

    def nfo(self, today) -> pd.DataFrame:
        if self._nfo_day != today:
            df = pd.DataFrame(self.kite.instruments("NFO"))
            df["expiry"] = pd.to_datetime(df.expiry).dt.date
            self._nfo, self._nfo_day = df, today
        return self._nfo

    def near_future(self, symbol: str, today) -> dict:
        df = self.nfo(today)
        df = df[(df.name == symbol) & (df.instrument_type == "FUT") & (df.expiry >= today)].sort_values("expiry")
        if df.empty:
            raise DataError(f"No live {symbol} future in the instrument list.")
        return df.iloc[0].to_dict()

    def _history(self, token: int, start: datetime, end: datetime, oi: bool) -> pd.DataFrame:
        parts, a = [], start
        while a <= end:
            b = min(a + timedelta(days=CHUNK_DAYS), end)
            parts += self.kite.historical_data(token, a, b, "5minute", continuous=False, oi=oi)
            time.sleep(self.pause)
            a = b + timedelta(seconds=1)
        return pd.DataFrame(parts)

    def collect_bars(self, symbol: str, now: datetime, days: int = 5) -> dict:
        """Refresh recent futures and spot bars. The bar still forming is never stored."""
        start = (now - timedelta(days=days)).replace(hour=9, minute=0, second=0, microsecond=0)
        fut = self.near_future(symbol, now.date())
        spot_key = SPOT[symbol]
        spot_token = self.kite.ltp([spot_key])[spot_key]["instrument_token"]
        report = {}
        for kind, token, expiry in (("FUT", fut["instrument_token"], fut["expiry"]), ("SPOT", spot_token, None)):
            df = self._history(int(token), start, now, kind == "FUT")
            if df.empty:
                report[kind] = {"rows_out": 0}
                continue
            df = df.rename(columns={"date": "ts"})
            ts = pd.to_datetime(df.ts)
            df["ts"] = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None) if ts.dt.tz is not None else ts
            df = df[df.ts + pd.Timedelta(minutes=5) <= now]
            if "oi" not in df:
                df["oi"] = None
            if kind == "FUT":
                # Before the previous monthly expiry this was a thinly traded far-month contract.
                df = df[df.ts.dt.date > expiry - timedelta(days=35)]
                # Older days belong to whichever contract was near then; do not overwrite them.
                df = self._only_new_contract_days(symbol, df, expiry)
            with self.sessions() as s:
                report[kind] = save_bars(s, df.assign(symbol=symbol, kind=kind, expiry=expiry, source="kite"))
        return report

    def _only_new_contract_days(self, symbol, df, expiry):
        from sqlalchemy import select
        from ..db import Bar
        with self.sessions() as s:
            rows = s.execute(select(Bar.ts, Bar.expiry).where(
                Bar.symbol == symbol, Bar.kind == "FUT", Bar.ts >= df.ts.min().to_pydatetime())).all()
        other = {r.ts.date() for r in rows if r.expiry is not None and r.expiry != expiry}
        return df[~df.ts.dt.date.isin(other)]

    def quote_future(self, symbol: str, now: datetime) -> dict:
        """Best bid and ask of the near future, to measure the spread a trade actually pays."""
        from ..db import FutureQuote
        fut = self.near_future(symbol, now.date())
        key = f"NFO:{fut['tradingsymbol']}"
        q = self.kite.quote([key]).get(key) or {}
        depth = q.get("depth") or {}
        top = lambda side, f: (depth.get(side) or [{}])[0].get(f)
        row = FutureQuote(symbol=symbol, ts=now.replace(microsecond=0), bid=top("buy", "price"), ask=top("sell", "price"),
                          bid_qty=top("buy", "quantity"), ask_qty=top("sell", "quantity"), ltp=q.get("last_price"))
        if not (row.bid and row.ask and row.ask >= row.bid):
            return {"stored": 0}
        with self.sessions() as s:
            s.merge(row)
            s.commit()
        return {"stored": 1}

    def snapshot_chain(self, symbol: str, now: datetime, strikes: int = 12, expiries: int = 2) -> dict:
        spot = self.kite.ltp([SPOT[symbol]])[SPOT[symbol]]["last_price"]
        df = self.nfo(now.date())
        df = df[(df.name == symbol) & df.instrument_type.isin(["CE", "PE"]) & (df.expiry >= now.date())]
        keep = sorted(df.expiry.unique())[:expiries]
        parts = []
        for e in keep:
            d = df[df.expiry == e]
            near = sorted(d.strike.unique(), key=lambda k: abs(k - spot))[:2 * strikes + 1]
            parts.append(d[d.strike.isin(near)])
        if not parts:
            raise DataError(f"No live {symbol} options in the instrument list.")
        want = pd.concat(parts)
        rows, keys = [], ("NFO:" + want.tradingsymbol).tolist()
        quotes: dict = {}
        for i in range(0, len(keys), 400):
            quotes.update(self.kite.quote(keys[i:i + 400]))
            time.sleep(self.pause)
        for r in want.itertuples():
            q = quotes.get("NFO:" + r.tradingsymbol)
            if not q:
                continue
            depth = q.get("depth") or {}
            best = lambda side: ((depth.get(side) or [{}])[0].get("price") or None)
            rows.append({"symbol": symbol, "ts": now, "expiry": r.expiry, "strike": r.strike, "right": r.instrument_type,
                         "ltp": q.get("last_price"), "bid": best("buy"), "ask": best("sell"), "iv": None,
                         "oi": q.get("oi"), "volume": q.get("volume"), "source": "kite"})
        if not rows:
            return {"rows_out": 0}
        with self.sessions() as s:
            return save_snapshots(s, pd.DataFrame(rows))

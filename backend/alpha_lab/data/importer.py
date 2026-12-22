"""Import history from CSV, Parquet or a zip of CSVs, at tick or bar resolution.

Kite does not serve intraday candles for expired contracts, so real research history
has to come from files you already have or buy.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import pandas as pd

from .store import DataError, naive_ist, save_bars, save_option_bars, save_snapshots

ALIASES = {
    "ts": ["ts", "timestamp", "datetime", "date_time", "exchange_timestamp"],
    "date": ["date", "trade_date"], "time": ["time", "trade_time"],
    "open": ["open", "o"], "high": ["high", "h"], "low": ["low", "l"], "close": ["close", "c"],
    "ltp": ["ltp", "last_price", "price", "last_traded_price"],
    "volume": ["volume", "vol", "traded_qty", "ltq", "last_quantity"],
    "oi": ["oi", "open_interest", "openinterest"],
    "expiry": ["expiry", "expiry_date", "exp"], "strike": ["strike", "strike_price"],
    "right": ["right", "option_type", "instrument_type", "type", "cp"],
    "bid": ["bid", "bid_price", "buy_price"], "ask": ["ask", "ask_price", "sell_price", "offer"],
    "iv": ["iv", "implied_volatility"],
}


def read_frames(path: str | Path):
    """Yield one frame per file, so a large zip never sits in memory at once."""
    path = Path(path)
    if path.is_dir():
        for p in sorted(path.iterdir()):
            if p.is_dir() or p.suffix.lower() in (".csv", ".parquet", ".zip", ".gz"):
                yield from read_frames(p)
    elif path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            for name in sorted(z.namelist()):
                if name.lower().endswith(".csv"):
                    with z.open(name) as f:
                        yield f"{path.name}:{name}", pd.read_csv(f)
    elif path.suffix.lower() == ".parquet":
        yield path.name, pd.read_parquet(path)
    else:
        yield path.name, pd.read_csv(path)


# Vendor tickers that pack the contract into one name, e.g. GFDL's NIFTY03JUL2522800PE.NFO
PACKED = re.compile(r"^(?P<underlying>[A-Z&]+?)(?P<expiry>\d{2}[A-Z]{3}\d{2})(?P<strike>\d+(?:\.\d+)?)(?P<right>CE|PE)(?:\.NFO)?$")


def unpack_tickers(df: pd.DataFrame) -> pd.DataFrame | None:
    """If the file names each option in one ticker column (GFDL style), split it into underlying,
    expiry, strike and right. Returns None when the file is not in that form."""
    col = next((c for c in df.columns if str(c).strip().lower() in ("ticker", "symbol", "tradingsymbol", "instrument")), None)
    if col is None or {"expiry", "strike"} & {str(c).strip().lower() for c in df.columns}:
        return None
    parts = df[col].astype(str).str.strip().str.upper().str.extract(PACKED)
    if parts.underlying.notna().mean() < .9:
        return None
    out = df.drop(columns=[col]).join(parts).dropna(subset=["underlying"])
    out["expiry"] = pd.to_datetime(out.expiry, format="%d%b%y").dt.date
    out["strike"] = out.strike.astype(float)
    return out


def normalise(df: pd.DataFrame, columns: dict | None = None, dayfirst: bool = False) -> pd.DataFrame:
    """Rename columns to ours. `columns` maps our name to the file's name and wins over guesses."""
    packed = unpack_tickers(df) if not columns else None
    if packed is not None:
        df = packed
        dayfirst = True                     # GFDL writes dates as DD/MM/YYYY
    lower = {str(c).strip().lower().replace(" ", "_"): c for c in df.columns}
    rename = {}
    for ours, names in ALIASES.items():
        chosen = (columns or {}).get(ours)
        if chosen is not None:
            if chosen not in df.columns:
                raise DataError(f"Column '{chosen}' (for {ours}) is not in the file. It has: {', '.join(map(str, df.columns))}")
            rename[chosen] = ours
        else:
            hit = next((lower[n] for n in names if n in lower and lower[n] not in rename), None)
            if hit is not None:
                rename[hit] = ours
    out = df.rename(columns=rename)
    out = out.loc[:, ~out.columns.duplicated()]
    if "ts" in out:
        out["ts"] = naive_ist(pd.to_datetime(out.ts, dayfirst=dayfirst))
    elif {"date", "time"} <= set(out):
        out["ts"] = pd.to_datetime(out.date.astype(str) + " " + out.time.astype(str), dayfirst=dayfirst)
    elif "date" in out:
        out["ts"] = naive_ist(pd.to_datetime(out.date, dayfirst=dayfirst))
    else:
        raise DataError(f"No timestamp column found. Columns: {', '.join(map(str, df.columns))}")
    if "expiry" in out and packed is None:
        out["expiry"] = pd.to_datetime(out.expiry, dayfirst=dayfirst).dt.date
    if "right" in out:
        out["right"] = out.right.astype(str).str.upper().replace({"C": "CE", "P": "PE", "CALL": "CE", "PUT": "PE"})
    return out


def to_bars(df: pd.DataFrame, volume_is_cumulative: bool = False, every: str = "5min") -> pd.DataFrame:
    """Resample ticks or finer bars to `every` (5 minutes, or 1 minute for FUT1/SPT1). For futures, keep the
    nearest live contract each day."""
    if "expiry" in df:
        live = df[pd.to_datetime(df.expiry) >= df.ts.dt.normalize()]
        near = live.groupby(live.ts.dt.normalize())["expiry"].transform("min")
        df = live[live.expiry == near]
    df = df.sort_values("ts").set_index("ts")
    if "volume" not in df:
        df["volume"] = float("nan")
    if "oi" not in df:
        df["oi"] = float("nan")
    if volume_is_cumulative:
        inc = df.volume.groupby(df.index.normalize()).diff()
        df["volume"] = inc.fillna(df.volume).clip(lower=0)
    g = df.resample(every, label="left", closed="left", origin="start_day")
    if {"open", "high", "low", "close"} <= set(df):
        out = g.agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    elif "ltp" in df:
        out = g["ltp"].ohlc()
    else:
        raise DataError("Need open/high/low/close columns, or a price/ltp column for ticks.")
    out["volume"] = g["volume"].sum(min_count=1)
    out["oi"] = g["oi"].last()
    out["expiry"] = g["expiry"].last() if "expiry" in df else None
    return out.dropna(subset=["close"]).reset_index()


def import_bars(session, path, symbol: str, kind: str = "FUT", columns=None, dayfirst=False,
                volume_is_cumulative=False, log=print) -> dict:
    total: dict = {}
    for name, raw in read_frames(path):
        bars = to_bars(normalise(raw, columns, dayfirst), volume_is_cumulative, "1min" if kind in ("FUT1", "SPT1") else "5min")
        report = save_bars(session, bars.assign(symbol=symbol, kind=kind, source="import"))
        log(f"{name}: {report['rows_out']} bars stored, {report['rows_in'] - report['rows_out']} rejected")
        for k, v in report.items():
            total[k] = total.get(k, 0) + v
    if not total:
        raise DataError(f"No CSV or Parquet files found in {path}")
    return total


def import_options(session, path, symbol: str, columns=None, dayfirst=False, every: str = "5min",
                   max_expiries: int = 2, log=print) -> dict:
    """Store the last quote at or before each `every` boundary, for the nearest expiries."""
    total: dict = {}
    for name, raw in read_frames(path):
        df = normalise(raw, columns, dayfirst)
        if "underlying" in df:
            df = df[df.underlying == symbol]        # a file of many underlyings: keep only this one
            if df.empty:
                continue
        missing = {"expiry", "strike", "right"} - set(df)
        if missing:
            raise DataError(f"{name}: option files need {', '.join(sorted(missing))}")
        if "ltp" not in df and "close" in df:
            df["ltp"] = df["close"]
        df = df[pd.to_datetime(df.expiry) >= df.ts.dt.normalize()]
        rank = df.groupby(df.ts.dt.normalize())["expiry"].rank(method="dense")
        df = df[rank <= max_expiries].sort_values("ts")
        # Stamp with the boundary AFTER the quote: a snapshot may only claim what was known by then.
        df["ts"] = df.ts.dt.ceil(every)
        keys = ["ts", "expiry", "strike", "right"]
        df = df.drop_duplicates(keys, keep="last")
        for c in ("bid", "ask", "iv", "oi", "volume", "ltp"):
            if c not in df:
                df[c] = float("nan")
        report = save_snapshots(session, df.assign(symbol=symbol, source="import"))
        log(f"{name}: {report['rows_out']} option quotes stored")
        for k, v in report.items():
            total[k] = total.get(k, 0) + v
    if not total:
        raise DataError(f"No CSV or Parquet files found in {path}")
    return total


# ---------------------------------------------------------------- NSE F&O bhavcopy (end of day)
OLD = {"INSTRUMENT": "kind", "SYMBOL": "underlying", "EXPIRY_DT": "expiry", "STRIKE_PR": "strike", "OPTION_TYP": "right",
       "CLOSE": "ltp", "OPEN_INT": "oi", "CONTRACTS": "volume", "TIMESTAMP": "date"}
UDIFF = {"FinInstrmTp": "kind", "TckrSymb": "underlying", "XpryDt": "expiry", "StrkPric": "strike", "OptnTp": "right",
         "ClsPric": "ltp", "OpnIntrst": "oi", "TtlTradgVol": "volume", "TradDt": "date"}


def read_bhavcopy(df: pd.DataFrame) -> pd.DataFrame:
    """One day's NSE F&O bhavcopy, old (fo02JAN2023bhav.csv) or UDiFF (BhavCopy_NSE_FO_..._F_0000.csv), as index options."""
    cols = {str(c).strip(): c for c in df.columns}
    if "TckrSymb" in cols:
        out = df.rename(columns={cols[k]: v for k, v in UDIFF.items() if k in cols})
        out = out[out.kind.astype(str).str.strip() == "IDO"]
        out["expiry"] = pd.to_datetime(out.expiry).dt.date
        out["date"] = pd.to_datetime(out.date)
    elif "INSTRUMENT" in cols:
        out = df.rename(columns={cols[k]: v for k, v in OLD.items() if k in cols})
        out = out[out.kind.astype(str).str.strip() == "OPTIDX"]
        out["expiry"] = pd.to_datetime(out.expiry.astype(str).str.strip().str.title(), format="%d-%b-%Y").dt.date
        out["date"] = pd.to_datetime(out.date.astype(str).str.strip().str.title(), format="%d-%b-%Y")
    else:
        raise DataError("Not an NSE F&O bhavcopy: expected INSTRUMENT (old format) or TckrSymb (UDiFF) columns.")
    out = out.assign(underlying=out.underlying.astype(str).str.strip(), right=out.right.astype(str).str.strip().str.upper())
    for c in ("strike", "ltp", "oi", "volume"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out[["date", "underlying", "expiry", "strike", "right", "ltp", "oi", "volume"]]


def import_bhavcopy(session, path, symbol: str, until=None, max_expiries: int = 2, width: float = .20, log=print) -> dict:
    """End-of-day option prices from NSE bhavcopies, stamped at 15:30. Only contracts that traded that
    day are kept (an untraded contract's close is stale), for the two nearest expiries and the two nearest
    monthly expiries (the last expiry of each month), and strikes within `width` of the forward. Days that already have intraday quotes from another source are left alone."""
    from sqlalchemy import func, select
    from ..db import OptionSnapshot
    have = {pd.Timestamp(d).normalize() for (d,) in session.execute(
        select(func.date(OptionSnapshot.ts)).where(OptionSnapshot.symbol == symbol, OptionSnapshot.source != "bhavcopy").distinct())}
    total, days, skipped = {}, 0, 0
    for name, raw in read_frames(path):
        try:
            df = read_bhavcopy(raw)
        except DataError:
            continue
        df = df[(df.underlying == symbol) & (df.volume > 0) & (df.ltp > 0)]
        if df.empty:
            continue
        day = df.date.iloc[0].normalize()
        if (until is not None and day > pd.Timestamp(until)) or day in have:
            skipped += 1
            continue
        df = df[pd.to_datetime(df.expiry) >= day]
        exps = sorted(df.expiry.unique())
        monthly = sorted(pd.Series(exps).groupby(pd.to_datetime(pd.Series(exps)).dt.to_period("M")).max())
        near = exps[:max_expiries]
        df = df[df.expiry.isin(set(near) | set(monthly[:2]))]
        w = df[df.expiry == near[0]].pivot_table(index="strike", columns="right", values="ltp").dropna()
        if w.empty or "CE" not in w or "PE" not in w:
            continue
        k0 = (w.CE - w.PE).abs().idxmin()
        fwd = k0 + w.loc[k0, "CE"] - w.loc[k0, "PE"]
        df = df[(df.strike - fwd).abs() <= width * fwd]
        snap = df.assign(ts=day + pd.Timedelta(hours=15, minutes=30), bid=float("nan"), ask=float("nan"), iv=float("nan"),
                         symbol=symbol, source="bhavcopy")
        report = save_snapshots(session, snap[["symbol", "ts", "expiry", "strike", "right", "ltp", "bid", "ask", "iv", "oi", "volume", "source"]])
        days += 1
        for k, v in report.items():
            total[k] = total.get(k, 0) + v
        if days % 100 == 0:
            log(f"{days} days imported, latest {day.date()}")
    if not days and not skipped:
        raise DataError(f"No NSE F&O bhavcopy files for {symbol} found in {path}")
    log(f"{days} days imported; {skipped} skipped (after {until} or already holding intraday quotes)")
    return {**total, "days": days, "skipped": skipped}



def import_option_bars(session, path, symbol: str, width: float = .03, columns=None, dayfirst=False, log=print) -> dict:
    """1-minute option OHLC for the nearest expiry, strikes within `width` of the day's forward. GFDL files
    (one packed ticker per contract, a bar stamped at its last second) and ordinary files with expiry,
    strike, right and OHLC columns are read. Bars are stamped at the minute's start."""
    total: dict = {}
    for name, raw in read_frames(path):
        df = normalise(raw, columns, dayfirst)
        if "underlying" in df:
            df = df[df.underlying == symbol]
        if df.empty:
            continue
        if not {"expiry", "strike", "right", "open", "high", "low", "close"} <= set(df):
            raise DataError(f"{name}: option bars need expiry, strike, right and open/high/low/close")
        df = df.assign(ts=df.ts.dt.floor("1min"), expiry=pd.to_datetime(df.expiry).dt.date)
        out = []
        for day, g in df.groupby(df.ts.dt.normalize()):
            g = g[pd.to_datetime(g.expiry) >= day]
            if g.empty:
                continue
            g = g[g.expiry == g.expiry.min()]
            w = g.pivot_table(index=["ts", "strike"], columns="right", values="close", aggfunc="last").dropna()
            if w.empty or "CE" not in w or "PE" not in w:
                continue
            w = w.assign(d=(w.CE - w.PE).abs(), f=w.index.get_level_values("strike") + w.CE - w.PE).reset_index()
            fwd = float(w.sort_values("d").drop_duplicates("ts").f.median())
            out.append(g[(g.strike - fwd).abs() <= width * fwd])
        if not out:
            continue
        bars = pd.concat(out)
        for c in ("volume", "oi"):
            if c not in bars:
                bars[c] = float("nan")
        report = save_option_bars(session, bars.assign(symbol=symbol, source="import"))
        log(f"{name}: {report['rows_out']:,} option bars stored")
        for k, v in report.items():
            total[k] = total.get(k, 0) + v
    if not total:
        raise DataError(f"No option bars for {symbol} found in {path}")
    return total

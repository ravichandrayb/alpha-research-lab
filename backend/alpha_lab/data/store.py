"""Reading and writing market data, plus the quality checks every write goes through."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time

import numpy as np
import pandas as pd
from sqlalchemy import delete, func, select
from sqlalchemy.dialects import postgresql, sqlite

from ..config import BAR_MINUTES
from ..db import Bar, OptionBar, OptionSnapshot
from .options import chain_metrics

BAR = pd.Timedelta(minutes=BAR_MINUTES)
BAR_COLS = ["symbol", "kind", "ts", "expiry", "open", "high", "low", "close", "volume", "oi", "source"]
SNAP_COLS = ["symbol", "ts", "expiry", "strike", "right", "ltp", "bid", "ask", "iv", "oi", "volume", "source"]


class DataError(ValueError):
    pass


@dataclass
class Dataset:
    """Everything the research engine sees for one symbol. `fut` is indexed by bar start."""
    symbol: str
    fut: pd.DataFrame
    chain: pd.DataFrame        # one row per snapshot time: IV, skew, PCR and so on
    peer: pd.DataFrame         # the related index's futures bars
    sources: tuple = ()

    @property
    def synthetic(self) -> bool:
        return "synthetic" in self.sources

    def upto(self, bar_ts) -> "Dataset":
        """The dataset exactly as it stood when the bar starting at `bar_ts` closed."""
        end = pd.Timestamp(bar_ts) + BAR
        return Dataset(self.symbol, self.fut.loc[:bar_ts], self.chain.loc[:end], self.peer.loc[:bar_ts], self.sources)


def naive_ist(ts: pd.Series) -> pd.Series:
    ts = pd.to_datetime(ts)
    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    return ts


def clean_bars(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Reject bars that cannot be right. Returns the good rows and a count of each problem."""
    df = df.copy()
    df["ts"] = naive_ist(df["ts"])
    report = {"rows_in": len(df)}
    price = df[["open", "high", "low", "close"]]
    checks = {
        "missing_or_nonpositive_price": price.isna().any(axis=1) | (price <= 0).any(axis=1),
        "high_low_inconsistent": (df.high < price.max(axis=1) - 1e-9) | (df.low > price.min(axis=1) + 1e-9),
        "outside_session": (df.ts.dt.time < time(9, 15)) | (df.ts.dt.time >= time(15, 30)),
        "off_grid": (df.ts.dt.minute % np.where(df.kind.astype(str).str.endswith("1"), 1, BAR_MINUTES) != 0) | (df.ts.dt.second != 0),
        "negative_volume_or_oi": (df.volume.fillna(0) < 0) | (df.oi.fillna(0) < 0),
    }
    bad = pd.Series(False, index=df.index)
    for name, mask in checks.items():
        report[name] = int(mask.sum())
        bad |= mask
    out = df[~bad]
    dup = out.duplicated(["symbol", "kind", "ts"], keep="last")
    report["duplicates"] = int(dup.sum())
    out = out[~dup]
    report["rows_out"] = len(out)
    return out, report


def _upsert(session, model, rows: list[dict], keys: list[str]) -> None:
    if not rows:
        return
    dialect = session.get_bind().dialect.name
    insert = {"postgresql": postgresql.insert, "sqlite": sqlite.insert}[dialect]
    table = model.__table__
    chunk = max(1, (30000 if dialect == "sqlite" else 60000) // len(rows[0]))
    for i in range(0, len(rows), chunk):
        stmt = insert(table).values(rows[i:i + chunk])
        updates = {c: stmt.excluded[c] for c in rows[0] if c not in keys}
        session.execute(stmt.on_conflict_do_update(index_elements=keys, set_=updates))


def _records(df: pd.DataFrame, cols: list[str]) -> list[dict]:
    df = df.reindex(columns=cols).astype(object)
    return df.where(df.notna(), None).to_dict("records")


def save_bars(session, df: pd.DataFrame) -> dict:
    good, report = clean_bars(df)
    good = good.assign(ts=[t.to_pydatetime() for t in good.ts])
    _upsert(session, Bar, _records(good, BAR_COLS), ["symbol", "kind", "ts"])
    session.commit()
    return report


def save_snapshots(session, df: pd.DataFrame) -> dict:
    df = df.copy()
    df["ts"] = naive_ist(df["ts"])
    keys = ["symbol", "ts", "expiry", "strike", "right"]
    crossed = df.bid.notna() & df.ask.notna() & (df.bid > df.ask)
    bad = df[keys].isna().any(axis=1) | ~df.right.isin(["CE", "PE"]) | (df.ltp.fillna(0) < 0) | crossed
    good = df[~bad].drop_duplicates(keys, keep="last")
    good = good.assign(ts=[t.to_pydatetime() for t in good.ts])
    recs = [{("option_right" if k == "right" else k): v for k, v in r.items()} for r in _records(good, SNAP_COLS)]
    _upsert(session, OptionSnapshot, recs, ["symbol", "ts", "expiry", "strike", "option_right"])
    session.commit()
    return {"rows_in": len(df), "rejected": int(bad.sum()), "rows_out": len(good)}


def load_bars(session, symbol: str, kind: str = "FUT", start=None, end=None) -> pd.DataFrame:
    q = select(Bar.ts, Bar.expiry, Bar.open, Bar.high, Bar.low, Bar.close, Bar.volume, Bar.oi, Bar.source).where(
        Bar.symbol == symbol, Bar.kind == kind).order_by(Bar.ts)
    if start is not None:
        q = q.where(Bar.ts >= start)
    if end is not None:
        q = q.where(Bar.ts <= end)
    df = pd.DataFrame(session.execute(q).all(),
                      columns=["ts", "expiry", "open", "high", "low", "close", "volume", "oi", "source"])
    df["ts"] = pd.to_datetime(df.ts)
    num = ["open", "high", "low", "close", "volume", "oi"]
    df[num] = df[num].astype(float)
    return df.set_index("ts")


def load_snapshots(session, symbol: str, start=None, end=None) -> pd.DataFrame:
    o = OptionSnapshot
    q = select(o.ts, o.expiry, o.strike, o.right, o.ltp, o.bid, o.ask, o.iv, o.oi, o.volume).where(o.symbol == symbol)
    if start is not None:
        q = q.where(o.ts >= start)
    if end is not None:
        q = q.where(o.ts <= end)
    df = pd.DataFrame(session.execute(q).all(),
                      columns=["ts", "expiry", "strike", "right", "ltp", "bid", "ask", "iv", "oi", "volume"])
    df["ts"] = pd.to_datetime(df.ts)
    num = ["strike", "ltp", "bid", "ask", "iv", "oi", "volume"]
    df[num] = df[num].astype(float)
    return df.sort_values(["ts", "expiry", "strike", "right"]).reset_index(drop=True)


def load_dataset(session, symbol: str, peer: str, start=None, end=None) -> Dataset:
    fut = load_bars(session, symbol, "FUT", start, end)
    if fut.empty:
        raise DataError(f"No futures bars stored for {symbol}. Import history or run the collector first.")
    spot = load_bars(session, symbol, "SPOT", start, end)
    fut["spot"] = spot["close"].reindex(fut.index)
    peer_df = load_bars(session, peer, "FUT", start, end)
    snaps = load_snapshots(session, symbol, start, None if end is None else pd.Timestamp(end) + BAR)
    sources = tuple(sorted(set(fut.source) | set(peer_df.source)))
    chain = chain_metrics(snaps, fut)
    return Dataset(symbol, fut.drop(columns="source"), chain, peer_df.drop(columns="source"), sources)


def drop_short_sessions(ds: Dataset, min_bars: int) -> tuple[Dataset, list]:
    """Set aside special sessions (Diwali Muhurat trading, emergency half days): an hour of thin
    trading is not comparable with a normal session and distorts day-level characteristics."""
    if min_bars <= 0 or ds.fut.empty:
        return ds, []
    day = ds.fut.index.normalize()
    n = pd.Series(1, index=ds.fut.index).groupby(day).sum()
    short = n[n < min_bars].index
    if not len(short):
        return ds, []
    keep = ~day.isin(short)
    peer = ds.peer[~ds.peer.index.normalize().isin(short)] if len(ds.peer) else ds.peer
    chain = ds.chain[~ds.chain.index.normalize().isin(short)] if len(ds.chain) else ds.chain
    return Dataset(ds.symbol, ds.fut[keep], chain, peer, ds.sources), [{"day": str(d.date()), "bars": int(n[d])} for d in short]


def coverage(session) -> list[dict]:
    """What is stored, for the CLI and dashboard."""
    out = []
    q = select(Bar.symbol, Bar.kind, func.count(), func.min(Bar.ts), func.max(Bar.ts), func.min(Bar.source),
               func.max(Bar.source)).group_by(Bar.symbol, Bar.kind)
    for s, k, n, a, b, s1, s2 in session.execute(q):
        out.append({"symbol": s, "kind": k, "rows": n, "from": a, "to": b, "synthetic": "synthetic" in (s1, s2)})
    o = OptionSnapshot
    q = select(o.symbol, func.count(), func.min(o.ts), func.max(o.ts), func.min(o.source), func.max(o.source)).group_by(o.symbol)
    for s, n, a, b, s1, s2 in session.execute(q):
        out.append({"symbol": s, "kind": "OPTIONS", "rows": n, "from": a, "to": b, "synthetic": "synthetic" in (s1, s2)})
    return sorted(out, key=lambda r: (r["symbol"], r["kind"]))


def delete_synthetic(session) -> int:
    n = session.execute(delete(Bar).where(Bar.source == "synthetic")).rowcount
    n += session.execute(delete(OptionSnapshot).where(OptionSnapshot.source == "synthetic")).rowcount
    session.commit()
    return n


def has_mixed_sources(session) -> bool:
    kinds = set(session.scalars(select(Bar.source).distinct()))
    return "synthetic" in kinds and len(kinds) > 1


def last_bar_ts(session, symbol: str) -> datetime | None:
    return session.scalar(select(func.max(Bar.ts)).where(Bar.symbol == symbol, Bar.kind == "FUT"))


OBAR_COLS = ["symbol", "ts", "expiry", "strike", "right", "open", "high", "low", "close", "volume", "oi", "source"]


def save_option_bars(session, df: pd.DataFrame) -> dict:
    df = df.copy()
    df["ts"] = naive_ist(df["ts"])
    keys = ["symbol", "ts", "expiry", "strike", "right"]
    px = df[["open", "high", "low", "close"]]
    bad = (df[keys].isna().any(axis=1) | ~df.right.isin(["CE", "PE"]) | px.isna().any(axis=1) | (px < 0).any(axis=1)
           | (df.high < px.max(axis=1) - 1e-9) | (df.low > px.min(axis=1) + 1e-9))
    good = df[~bad].drop_duplicates(keys, keep="last")
    good = good.assign(ts=[t.to_pydatetime() for t in good.ts])
    recs = [{("option_right" if k == "right" else k): v for k, v in r.items()} for r in _records(good, OBAR_COLS)]
    _upsert(session, OptionBar, recs, ["symbol", "ts", "expiry", "strike", "option_right"])
    session.commit()
    return {"rows_in": len(df), "rejected": int(bad.sum()), "rows_out": len(good)}


def load_option_bars(session, symbol: str, start=None, end=None) -> pd.DataFrame:
    o = OptionBar
    q = select(o.ts, o.expiry, o.strike, o.right, o.open, o.high, o.low, o.close).where(o.symbol == symbol).order_by(o.ts)
    if start is not None:
        q = q.where(o.ts >= start)
    if end is not None:
        q = q.where(o.ts <= end)
    df = pd.DataFrame(session.execute(q).all(), columns=["ts", "expiry", "strike", "right", "open", "high", "low", "close"])
    df["ts"] = pd.to_datetime(df.ts)
    for c in ("strike", "open", "high", "low", "close"):
        df[c] = df[c].astype(float)
    return df

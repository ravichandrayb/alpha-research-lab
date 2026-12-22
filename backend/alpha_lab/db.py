"""Database schema. PostgreSQL in normal use, SQLite for tests and quick trials.

All timestamps are naive IST. A bar's `ts` is its START, as Kite reports it.
"""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from sqlalchemy import (JSON, Boolean, Column, Date, DateTime, Float, ForeignKey, Index, Integer, String, Text,
                        UniqueConstraint, create_engine, event)
from sqlalchemy.orm import declarative_base, sessionmaker

from .config import database_url

Base = declarative_base()
IST = ZoneInfo("Asia/Kolkata")


def now_ist() -> datetime:
    return datetime.now(IST).replace(tzinfo=None)


class Bar(Base):
    __tablename__ = "bars"
    symbol = Column(String(20), primary_key=True)
    kind = Column(String(4), primary_key=True)            # FUT or SPOT (5-minute); FUT1 or SPT1 (1-minute)
    ts = Column(DateTime, primary_key=True)
    expiry = Column(Date)                                  # contract the bar came from (FUT)
    open = Column(Float, nullable=False)
    high = Column(Float, nullable=False)
    low = Column(Float, nullable=False)
    close = Column(Float, nullable=False)
    volume = Column(Float)
    oi = Column(Float)
    source = Column(String(20), nullable=False)            # kite, import, synthetic


class OptionSnapshot(Base):
    __tablename__ = "option_snapshots"
    symbol = Column(String(20), primary_key=True)
    ts = Column(DateTime, primary_key=True)                # moment the quote was taken
    expiry = Column(Date, primary_key=True)
    strike = Column(Float, primary_key=True)
    right = Column("option_right", String(2), primary_key=True)  # CE or PE
    ltp = Column(Float)
    bid = Column(Float)
    ask = Column(Float)
    iv = Column(Float)
    oi = Column(Float)
    volume = Column(Float)
    source = Column(String(20), nullable=False)


class OptionBar(Base):
    """1-minute OHLC of one option contract, stamped at the minute's start, for exits that must know
    whether a target or a stop was touched first."""
    __tablename__ = "option_bars"
    symbol = Column(String(20), primary_key=True)
    ts = Column(DateTime, primary_key=True)
    expiry = Column(Date, primary_key=True)
    strike = Column(Float, primary_key=True)
    right = Column("option_right", String(2), primary_key=True)
    open = Column(Float, nullable=False)
    high = Column(Float, nullable=False)
    low = Column(Float, nullable=False)
    close = Column(Float, nullable=False)
    volume = Column(Float)
    oi = Column(Float)
    source = Column(String(20), nullable=False)


class FutureQuote(Base):
    """Top of the book for the near future, recorded by the live collector, to measure the real spread."""
    __tablename__ = "future_quotes"
    symbol = Column(String(20), primary_key=True)
    ts = Column(DateTime, primary_key=True)
    bid = Column(Float)
    ask = Column(Float)
    bid_qty = Column(Float)
    ask_qty = Column(Float)
    ltp = Column(Float)


class Observation(Base):
    """A hypothesis kept for further research. Its rule is frozen when it is kept and never re-tuned."""
    __tablename__ = "observations"
    id = Column(Integer, primary_key=True)
    hypothesis_id = Column(Integer, ForeignKey("hypotheses.id"), nullable=False, unique=True)
    symbol = Column(String(20), nullable=False)
    rule = Column(JSON, nullable=False)
    data_end = Column(DateTime, nullable=False)       # last bar the rule could have seen
    note = Column(Text)
    created_at = Column(DateTime, default=now_ist)


class Job(Base):
    __tablename__ = "discovery_jobs"
    id = Column(Integer, primary_key=True)
    symbol = Column(String(20), nullable=False)
    status = Column(String(12), nullable=False, default="queued")   # queued, running, done, failed
    stage = Column(String(80), default="Waiting to start")
    progress = Column(Float, default=0.0)
    config = Column(JSON, nullable=False)
    summary = Column(JSON, default=dict)
    error = Column(Text)
    pid = Column(Integer)
    created_at = Column(DateTime, default=now_ist)
    finished_at = Column(DateTime)


class Pattern(Base):
    """A recurring market condition or diagnostic. Descriptive, not a trade."""
    __tablename__ = "market_patterns"
    id = Column(Integer, primary_key=True)
    job_id = Column(Integer, ForeignKey("discovery_jobs.id"), index=True, nullable=False)
    engine = Column(String(20), nullable=False)
    title = Column(String(200), nullable=False)
    detail = Column(Text)
    data = Column(JSON, default=dict)


class Hypothesis(Base):
    __tablename__ = "hypotheses"
    id = Column(Integer, primary_key=True)
    job_id = Column(Integer, ForeignKey("discovery_jobs.id"), index=True, nullable=False)
    signature = Column(String(40), index=True, nullable=False)
    symbol = Column(String(20), nullable=False)
    engine = Column(String(20), nullable=False)
    title = Column(Text, nullable=False)
    spec = Column(JSON, nullable=False)
    status = Column(String(12), nullable=False)            # accepted, held, rejected
    failed_gate = Column(String(40))
    discovery = Column(JSON, default=dict)
    evidence = Column(JSON, default=dict)
    score = Column(Float)
    created_at = Column(DateTime, default=now_ist)


class Strategy(Base):
    """An accepted hypothesis turned into a frozen, versioned trading rule."""
    __tablename__ = "strategies"
    __table_args__ = (UniqueConstraint("signature", "version"),)
    id = Column(Integer, primary_key=True)
    hypothesis_id = Column(Integer, ForeignKey("hypotheses.id"), nullable=False)
    signature = Column(String(40), nullable=False)
    version = Column(Integer, nullable=False, default=1)
    symbol = Column(String(20), nullable=False)
    title = Column(Text, nullable=False)
    rule = Column(JSON, nullable=False)                    # frozen thresholds
    structure = Column(String(16), nullable=False, default="futures")  # futures, credit_spread, debit_spread
    spread_replay = Column(JSON, default=dict)
    expectancy = Column(JSON, default=dict)
    score = Column(Float, nullable=False)
    status = Column(String(12), nullable=False, default="approved")    # approved, paper, suspended, retired
    synthetic = Column(Boolean, nullable=False, default=False)
    paper_from = Column(DateTime)
    last_bar = Column(DateTime)                            # last bar the paper engine processed
    decay = Column(JSON, default=dict)
    created_at = Column(DateTime, default=now_ist)


class PaperPosition(Base):
    __tablename__ = "paper_positions"
    id = Column(Integer, primary_key=True)
    strategy_id = Column(Integer, ForeignKey("strategies.id"), index=True, nullable=False)
    status = Column(String(10), nullable=False)            # pending, open, closed, cancelled
    direction = Column(Integer, nullable=False)
    signal_ts = Column(DateTime, nullable=False)
    entry_due = Column(DateTime, nullable=False)
    exit_due = Column(DateTime, nullable=False)
    entry_ts = Column(DateTime)
    entry_price = Column(Float)
    exit_ts = Column(DateTime)
    exit_price = Column(Float)
    qty = Column(Integer, nullable=False)
    legs = Column(JSON, default=list)
    gross_bps = Column(Float)
    net_bps = Column(Float)
    net_rupees = Column(Float)
    cost_bps = Column(Float)                               # total cost charged to this trade
    entry_spread_bps = Column(Float)                       # quoted half-spread at entry, when a quote was recorded
    exit_spread_bps = Column(Float)
    note = Column(Text)


class Decision(Base):
    """What the paper engine decided at each evaluation, and why."""
    __tablename__ = "paper_decisions"
    id = Column(Integer, primary_key=True)
    strategy_id = Column(Integer, ForeignKey("strategies.id"), index=True, nullable=False)
    ts = Column(DateTime, nullable=False)
    action = Column(String(4), nullable=False)             # BUY, SELL, HOLD
    reason = Column(Text, nullable=False)


class HoldoutLook(Base):
    """Every hypothesis that has ever been shown holdout data. Looks are never refunded."""
    __tablename__ = "holdout_looks"
    __table_args__ = (UniqueConstraint("symbol", "signature", "start", "end"),)
    id = Column(Integer, primary_key=True)
    symbol = Column(String(20), nullable=False)
    signature = Column(String(40), nullable=False)
    start = Column(DateTime, nullable=False)
    end = Column(DateTime, nullable=False)
    job_id = Column(Integer, nullable=False)


class Registration(Base):
    """A hypothesis written down, with its reason and fixed settings, before its results were seen.
    Registrations are never deleted: each one counts in the false-discovery correction for good."""
    __tablename__ = "registrations"
    id = Column(Integer, primary_key=True)
    key = Column(String(40), nullable=False)
    symbol = Column(String(20), nullable=False)
    signature = Column(String(40), nullable=False, unique=True)
    params = Column(JSON, nullable=False)
    reason = Column(Text)
    registered_at = Column(DateTime, nullable=False, default=now_ist)
    periods = Column(JSON, nullable=False)        # development and holdout, fixed when registered
    result = Column(JSON, default=dict)           # the latest evaluation
    holdout = Column(JSON)                         # set once, the first and only time the holdout is opened


Index("ix_snap_symbol_ts", OptionSnapshot.symbol, OptionSnapshot.ts)


def make_session(url: str | None = None):
    url = url or database_url()
    engine = create_engine(url, future=True, pool_pre_ping=True)
    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _pragma(conn, _):
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=10000")
    Base.metadata.create_all(engine)
    _add_missing_columns(engine)
    return sessionmaker(engine, expire_on_commit=False, future=True)


def _add_missing_columns(engine) -> None:
    """New nullable columns on existing tables. create_all only creates missing tables."""
    from sqlalchemy import inspect, text
    insp = inspect(engine)
    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            if not insp.has_table(table.name):
                continue
            have = {c["name"] for c in insp.get_columns(table.name)}
            for col in table.columns:
                if col.name not in have and col.nullable:
                    conn.execute(text(f'ALTER TABLE {table.name} ADD COLUMN {col.name} {col.type.compile(engine.dialect)}'))

"""All tunable settings in one place. A job stores the exact settings it ran with."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields

SYMBOLS = ("NIFTY", "BANKNIFTY", "FINNIFTY")
PEER = {"NIFTY": "BANKNIFTY", "BANKNIFTY": "NIFTY", "FINNIFTY": "BANKNIFTY"}

BAR_MINUTES = 5
SESSION_OPEN = "09:15"
SESSION_CLOSE = "15:30"
BARS_PER_SESSION = 75


def database_url() -> str:
    url = os.environ.get("DATABASE_URL", "sqlite:///alpha_lab.db")
    # SQLAlchemy needs the driver spelled out for psycopg 3.
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    return url


@dataclass
class ResearchConfig:
    symbol: str = "BANKNIFTY"
    horizons: tuple = (3, 6, 12)          # holding period in 5-minute bars: 15, 30, 60 min
    seed: int = 7

    # Chronological split of sessions. The holdout is only opened by candidates
    # that have already passed every other gate.
    min_session_bars: int = 30            # sessions shorter than this (Muhurat, half days) are set aside
    discovery_frac: float = 0.50
    validation_frac: float = 0.30         # the remainder is the holdout
    embargo_sessions: int = 1

    # Search size
    engines: tuple = ("statistical", "refinement", "regimes", "clustering", "nonlinear", "timeseries")
    pair_features: int = 28               # features (by mutual information) used for pair tests
    regime_features: int = 25             # conditions tested inside each market regime
    beam: int = 16                        # combinations carried forward at each refinement step
    family_cap: int = 2                   # at most this many look-alike candidates on the shortlist
    balance_shortlist: bool = True        # every direction and holding period gets places on the shortlist
    shortlist: int = 40                   # candidates sent on to validation
    min_rows: int = 100
    min_days: int = 40
    max_overlap: float = 0.70             # drop near-duplicates of a better candidate

    # Validation gates
    discovery_fdr: float = 0.10           # over EVERY hypothesis tried
    validation_fdr: float = 0.10          # over every shortlisted hypothesis, on fresh data
    min_trades: int = 40
    wf_folds: int = 5
    cv_folds: int = 5
    min_fold_win: float = 0.60
    holdout_opens: int = 3                # most candidates one run may show the holdout
    holdout_alpha: float = 0.10           # divided by the number of holdout looks so far
    cost_stress: float = 1.5              # slippage multiplier the edge must survive
    min_regime_win: float = 0.60
    min_regime_trades: int = 10
    max_month_share: float = 0.50
    bootstrap: int = 2000

    # Costs. "current" prices all history at today's rates: the question is whether the
    # edge would pay now, not whether it paid before STT went up. "historical" uses each date's rates.
    cost_mode: str = "current"
    slippage_bps: float = 1.0             # per side: half the spread PLUS impact, used while the spread is unmeasured
    spread_source: str = "auto"           # auto: measured once enough quotes are recorded; or "assumed", "measured"
    impact_bps: float = 0.25              # per side, added to the MEASURED half-spread only
    min_quotes: int = 1000                # recorded futures quotes needed before "auto" uses them
    min_quote_sessions: int = 10
    lots: int = 1

    def to_dict(self) -> dict:
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict | None) -> "ResearchConfig":
        d = d or {}
        known = {f.name: f for f in fields(cls)}
        unknown = set(d) - set(known)
        if unknown:
            raise ValueError(f"Unknown settings: {', '.join(sorted(unknown))}")
        cfg = cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})
        cfg.check()
        return cfg

    def check(self) -> None:
        if self.symbol not in SYMBOLS:
            raise ValueError(f"symbol must be one of {SYMBOLS}")
        if not self.horizons or any(not isinstance(h, int) or not 1 <= h <= 60 for h in self.horizons):
            raise ValueError("horizons must be whole numbers of bars between 1 and 60")
        if not (0 < self.discovery_frac and 0 < self.validation_frac
                and self.discovery_frac + self.validation_frac <= 0.9):
            raise ValueError("discovery and validation must leave at least 10% of sessions as holdout")
        if self.embargo_sessions < 1:
            raise ValueError("embargo_sessions must be at least 1")
        if self.slippage_bps < 0 or self.lots < 1:
            raise ValueError("slippage_bps must be >= 0 and lots >= 1")
        if self.spread_source not in ("auto", "assumed", "measured"):
            raise ValueError("spread_source must be 'auto', 'assumed' or 'measured'")
        if self.family_cap < 1:
            raise ValueError("family_cap must be at least 1")
        if self.impact_bps < 0:
            raise ValueError("impact_bps must be >= 0")
        if self.cost_mode not in ("current", "historical"):
            raise ValueError("cost_mode must be 'current' or 'historical'")

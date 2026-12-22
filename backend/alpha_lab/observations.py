"""Research observations: hypotheses that failed but point at something worth watching.

Keeping one freezes its rule exactly as validation learned it. From then on it is only ever
checked on data it has not seen:
  * new sessions, after the last bar of the job that found it;
  * the other indices, with cut-offs learned from each index's own discovery period.
It cannot be re-tuned. A new idea derived from it is a new hypothesis and goes through a
new discovery job, where it is counted like any other attempt.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
from sqlalchemy import select

from .config import PEER, SYMBOLS, ResearchConfig
from .data.store import DataError, drop_short_sessions, load_dataset
from .db import Hypothesis, Job, Observation, now_ist
from .features.engine import WARMUP_SESSIONS, compute
from .execution import CostModel
from .research import _ts
from .strategy.rules import forward_returns, freeze, mask, take_trades
from .validation.splits import main_split, rows
from .validation.stats import bootstrap_mean, summary

HISTORY = timedelta(days=70)          # enough past bars for every characteristic


def _config(job: Job) -> ResearchConfig:
    opts = {k: v for k, v in job.config.items() if k not in ("start", "end")}
    return ResearchConfig.from_dict({**opts, "symbol": job.symbol})


def keep(session, hypothesis_id: int, note: str = "") -> Observation:
    h = session.get(Hypothesis, hypothesis_id)
    if h is None:
        raise DataError("No such hypothesis.")
    old = session.scalar(select(Observation).where(Observation.hypothesis_id == h.id))
    if old:
        return old
    job = session.get(Job, h.job_id)
    cfg = _config(job)
    ds = load_dataset(session, h.symbol, PEER[h.symbol], _ts(job.config.get("start")), _ts(job.config.get("end"), True))
    feats = compute(ds)
    split = main_split(feats.index, cfg.discovery_frac, cfg.validation_frac, cfg.embargo_sessions, WARMUP_SESSIONS)
    learn = np.concatenate([split.discovery, split.validation])
    rule = freeze(h.spec, feats[rows(feats.index, learn)])
    end = pd.Timestamp((job.summary or {}).get("periods", {}).get("holdout", [None, str(ds.fut.index[-1].date())])[1]) + timedelta(hours=23, minutes=59)
    o = Observation(hypothesis_id=h.id, symbol=h.symbol, rule=rule, data_end=end.to_pydatetime(), note=note.strip() or None)
    session.add(o)
    session.commit()
    return o


def _test(session, symbol, rule, cfg, start, end, sessions_from=None, learn_frac=None) -> dict:
    ds, _ = drop_short_sessions(load_dataset(session, symbol, PEER[symbol], start, end), cfg.min_session_bars)
    feats = compute(ds)
    if learn_frac:
        # Another index: learn the cut-offs on its own discovery period, test on the rest.
        split = main_split(feats.index, cfg.discovery_frac, cfg.validation_frac, cfg.embargo_sessions, WARMUP_SESSIONS)
        rule = freeze({k: v for k, v in rule.items() if k != "costs"}, feats[rows(feats.index, split.discovery)])
        test = np.concatenate([split.validation, split.holdout])
    else:
        days = np.unique(feats.index.normalize().to_numpy())
        test = days[days > np.datetime64(sessions_from)]
    r = rows(feats.index, test)
    if not r.any():
        return {"trades": 0, "sessions": 0}
    sub = feats[r]
    fwd = forward_returns(ds.fut, rule["horizon"])[r] * 1e4
    i = take_trades(mask(rule, sub), fwd, rule["horizon"])
    cfg_s = ResearchConfig(**{**cfg.__dict__, "symbol": symbol})
    model = CostModel.from_db(session, symbol, cfg_s, now_ist().date(), feats)
    cost = model.round_trip(ds.fut, feats, rule["horizon"])[0][r][i]
    gross = rule["direction"] * fwd[i]
    day = sub.index.normalize().to_numpy()[i]
    s = summary(gross - cost, gross, day, len(test))
    s["interval"] = bootstrap_mean(gross - cost, day, cfg.bootstrap, cfg.seed)
    s["sessions"] = int(len(test))
    s["from"], s["to"] = str(test[0])[:10], str(test[-1])[:10]
    return s


def review(session, o: Observation) -> dict:
    h = session.get(Hypothesis, o.hypothesis_id)
    cfg = _config(session.get(Job, h.job_id))
    out = {"id": o.id, "hypothesis_id": h.id, "symbol": o.symbol, "title": h.title, "note": o.note,
           "kept": o.created_at.isoformat(), "data_end": o.data_end.isoformat(), "checks": []}
    try:
        res = _test(session, o.symbol, o.rule, cfg, o.data_end - HISTORY, None, sessions_from=o.data_end)
        out["checks"].append({"kind": "New data", "symbol": o.symbol, **res})
    except DataError as e:
        out["checks"].append({"kind": "New data", "symbol": o.symbol, "trades": 0, "error": str(e)})
    for other in SYMBOLS:
        if other == o.symbol:
            continue
        try:
            res = _test(session, other, o.rule, cfg, None, None, learn_frac=True)
            out["checks"].append({"kind": "Other index", "symbol": other, **res})
        except (DataError, ValueError):
            continue
    return out

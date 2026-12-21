"""Chronological splits by whole sessions, with an embargo between training and testing.

Every trade closes inside its own session, so one session of embargo removes any overlap
between a training outcome and a test signal. `check_disjoint` proves it for each split.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Split:
    discovery: np.ndarray      # arrays of session dates
    validation: np.ndarray
    holdout: np.ndarray


def sessions_of(index: pd.DatetimeIndex) -> np.ndarray:
    return np.unique(index.normalize().to_numpy())


def main_split(index, discovery_frac, validation_frac, embargo, warmup) -> Split:
    s = sessions_of(index)[warmup:]
    a = int(len(s) * discovery_frac)
    b = int(len(s) * (discovery_frac + validation_frac))
    return Split(s[:a], s[a + embargo:b], s[b + embargo:])


def walk_forward(train_start: np.ndarray, test: np.ndarray, folds: int, embargo: int):
    """Expanding window: learn on everything before the fold (less the embargo), test on the fold."""
    history = np.concatenate([train_start, test])
    for block in np.array_split(test, folds):
        if len(block) == 0:
            continue
        cut = np.searchsorted(history, block[0])
        yield history[:max(cut - embargo, 0)], block


def purged_kfold(sessions: np.ndarray, folds: int, embargo: int):
    """Each block is tested once; sessions within the embargo either side leave the training set."""
    pos = np.arange(len(sessions))
    for block in np.array_split(pos, folds):
        if len(block) == 0:
            continue
        keep = (pos < block[0] - embargo) | (pos > block[-1] + embargo)
        yield sessions[keep], sessions[block]


def rows(index: pd.DatetimeIndex, sessions: np.ndarray) -> np.ndarray:
    return np.isin(index.normalize().to_numpy(), sessions)


def check_disjoint(train: np.ndarray, test: np.ndarray, embargo: int, calendar: np.ndarray) -> bool:
    """True if no training session is inside, or within `embargo` sessions of, the test block."""
    if len(np.intersect1d(train, test)):
        return False
    tr, te = np.searchsorted(calendar, train), np.searchsorted(calendar, test)
    if len(tr) == 0:
        return True
    gap = np.abs(tr[:, None] - np.array([te.min(), te.max()])).min()
    return bool(gap > embargo)

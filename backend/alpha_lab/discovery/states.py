"""Unsupervised market states: K-means, Gaussian mixture and hidden Markov model.

Fitted models are stored as plain numbers (no pickles), so a live rule is reproducible.

The hidden Markov model is read with the FORWARD filter only. The usual `predict` call uses
Viterbi smoothing, which revises today's state using tomorrow's bars: a classic source of false alpha.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

STATE_FEATURES = ["vol_day_vs_week", "vol_ratio_12", "price_efficiency_12", "price_ret_12", "volume_tod_6",
                  "oi_change_12", "opt_iv_vs_realised", "rel_corr"]


def _matrix(model: dict, feats: pd.DataFrame) -> np.ndarray:
    x = feats.reindex(columns=model["features"]).to_numpy(float)
    x = (x - np.array(model["center"])) / np.array(model["scale"])
    return np.clip(x, -4, 4)


def fit_states(kind: str, k: int, feats: pd.DataFrame, seed: int) -> dict | None:
    cols = [c for c in STATE_FEATURES if c in feats and feats[c].notna().mean() > .5]
    x = feats[cols].dropna()
    if len(cols) < 3 or len(x) < 500:
        return None
    q1, med, q3 = (x.quantile(q) for q in (.25, .5, .75))
    scale = ((q3 - q1) / 1.35).replace(0, 1.0)
    model = {"kind": kind, "k": k, "features": cols, "center": med.tolist(), "scale": scale.tolist()}
    z = _matrix(model, x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "K-means":
            from sklearn.cluster import KMeans
            m = KMeans(k, n_init=5, random_state=seed).fit(z)
            model["means"] = m.cluster_centers_.tolist()
        elif kind == "Gaussian mixture":
            from sklearn.mixture import GaussianMixture
            m = GaussianMixture(k, covariance_type="diag", random_state=seed, reg_covar=1e-3).fit(z)
            model.update(means=m.means_.tolist(), vars=m.covariances_.tolist(), weights=m.weights_.tolist())
        elif kind == "Hidden Markov":
            from hmmlearn.hmm import GaussianHMM
            day = x.index.normalize()
            lengths = pd.Series(1, index=day).groupby(level=0).sum().to_numpy()
            m = GaussianHMM(k, covariance_type="diag", n_iter=40, random_state=seed, min_covar=1e-3).fit(z, lengths)
            var = np.array([np.diag(c) for c in m.covars_])
            model.update(means=m.means_.tolist(), vars=var.tolist(), weights=m.startprob_.tolist(), trans=m.transmat_.tolist())
        else:
            raise ValueError(kind)
    return model


def _loglik(z, means, var):
    means, var = np.array(means), np.array(var)
    return -.5 * (((z[:, None, :] - means) ** 2 / var) + np.log(2 * np.pi * var)).sum(axis=2)


def predict_states(model: dict, feats: pd.DataFrame) -> np.ndarray:
    """State for each bar, or -1 where an input is missing. Uses past and present only."""
    z = _matrix(model, feats)
    ok = ~np.isnan(z).any(axis=1)
    out = np.full(len(z), -1)
    if not ok.any():
        return out
    if model["kind"] == "K-means":
        out[ok] = ((z[ok][:, None, :] - np.array(model["means"])) ** 2).sum(axis=2).argmin(axis=1)
        return out
    ll = _loglik(z[ok], model["means"], model["vars"])
    if model["kind"] == "Gaussian mixture":
        out[ok] = (ll + np.log(np.array(model["weights"]) + 1e-300)).argmax(axis=1)
        return out
    # Forward filter, restarted each session so a live run and a long backtest agree exactly.
    start, trans = np.array(model["weights"]), np.array(model["trans"])
    day = feats.index.normalize().to_numpy()[ok]
    lik = np.exp(ll - ll.max(axis=1, keepdims=True))
    states = np.empty(len(lik), int)
    p = start
    for i in range(len(lik)):
        prior = start if i == 0 or day[i] != day[i - 1] else p @ trans
        p = prior * lik[i]
        s = p.sum()
        p = p / s if s > 0 else np.full(len(start), 1 / len(start))
        states[i] = p.argmax()
    out[ok] = states
    return out

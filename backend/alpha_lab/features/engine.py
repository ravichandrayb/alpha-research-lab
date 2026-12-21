"""Turns raw bars and option snapshots into market characteristics.

Rules every feature follows:
  * its value on a bar uses only what was known when that bar closed;
  * returns never span an overnight gap or a futures roll, unless the feature is about the gap;
  * values are scaled (by volatility or by the same time of day), so 2024 and 2026 are comparable.

`audit_lookahead` checks the first rule by experiment instead of trusting it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import BARS_PER_SESSION as DAY
from ..data.store import BAR, Dataset

WARMUP_SESSIONS = 30         # history needed before every feature is defined
MODULES = {
    "price": "Price behaviour", "volume": "Volume behaviour", "oi": "Derivatives positioning",
    "opt": "Options behaviour", "vol": "Volatility behaviour", "rel": "Market relationships", "time": "Session timing",
}


def module_of(feature: str) -> str:
    return feature.split("_", 1)[0]


def _z(s: pd.Series, w: int) -> pd.Series:
    r = s.rolling(w, min_periods=w // 2)
    return (s - r.mean()) / r.std().replace(0, np.nan)


def _tod_ratio(s: pd.Series, slot: np.ndarray, days: int = 10) -> pd.Series:
    """Value against the average of the same 5-minute slot over earlier sessions."""
    g = s.groupby(slot)
    base = g.transform(lambda x: x.shift(1).rolling(days, min_periods=days // 2).mean())
    return s / base.replace(0, np.nan)


def _base(df: pd.DataFrame) -> dict:
    day = df.index.normalize()
    first = pd.Series(day, index=df.index).ne(pd.Series(day, index=df.index).shift())
    prev = df.close.shift().where(~first, df.open)       # first bar of a day: open to close
    r = np.log(df.close / prev)
    tr = np.maximum(df.high, prev) - np.minimum(df.low, prev)
    return {"day": day, "first": first, "r": r, "tr": tr / df.close}


def compute(ds: Dataset) -> pd.DataFrame:
    df = ds.fut
    b = _base(df)
    day, r = b["day"], b["r"]
    slot = ((df.index - day).total_seconds() // 300).astype(int).to_numpy() - 111   # 09:15 is slot 0
    by_day = lambda s: s.groupby(day)
    f: dict[str, pd.Series] = {}
    rv_day = np.sqrt((r ** 2).rolling(DAY, min_periods=DAY // 2).mean())
    rv_wk = np.sqrt((r ** 2).rolling(5 * DAY, min_periods=2 * DAY).mean())
    c = df.close

    # ---- price behaviour
    bar_no = by_day(r).cumcount()
    for w in (1, 2, 3, 6, 12, 24, 36):
        intraday = r.rolling(w).sum().where(bar_no >= w - 1)
        f[f"price_ret_{w}"] = intraday / (rv_day * np.sqrt(w))
        if w >= 3:
            path = r.abs().rolling(w).sum().where(bar_no >= w - 1)
            f[f"price_efficiency_{w}"] = intraday / path.replace(0, np.nan)
            hi, lo = df.high.rolling(w).max().where(bar_no >= w - 1), df.low.rolling(w).min().where(bar_no >= w - 1)
            f[f"price_position_{w}"] = (c - lo) / (hi - lo).replace(0, np.nan)
            f[f"price_range_{w}"] = np.log(hi / lo) / (rv_day * np.sqrt(w))
            f[f"price_up_share_{w}"] = (r > 0).astype(float).rolling(w).mean().where(bar_no >= w - 1)
    for w in (75, 150, 375):
        f[f"price_trend_{w}"] = r.rolling(w, min_periods=w // 2).sum() / (rv_wk * np.sqrt(w))
    rng = (df.high - df.low).replace(0, np.nan)
    f["price_body"] = (c - df.open) / rng
    f["price_upper_wick"] = (df.high - np.maximum(c, df.open)) / rng
    f["price_lower_wick"] = (np.minimum(c, df.open) - df.low) / rng
    f["price_close_loc"] = (c - df.low) / rng
    d_open, d_hi, d_lo = by_day(df.open).transform("first"), by_day(df.high).cummax(), by_day(df.low).cummin()
    f["price_from_open"] = np.log(c / d_open) / (rv_day * np.sqrt(DAY))
    f["price_day_position"] = (c - d_lo) / (d_hi - d_lo).replace(0, np.nan)
    f["price_day_range"] = np.log(d_hi / d_lo) / (rv_wk * np.sqrt(DAY))
    typical = (df.high + df.low + c) / 3
    v = df.volume.fillna(0)
    vwap = by_day(typical * v).cumsum() / by_day(v).cumsum().replace(0, np.nan)
    f["price_vs_vwap"] = np.log(c / vwap) / (rv_day * np.sqrt(12))
    # First 30 minutes; undefined until that range is complete.
    orh = by_day(df.high.where(bar_no < 6)).transform("max").where(bar_no >= 5)
    orl = by_day(df.low.where(bar_no < 6)).transform("min").where(bar_no >= 5)
    f["price_vs_opening_range"] = (c - (orh + orl) / 2) / (orh - orl).replace(0, np.nan)
    daily = pd.DataFrame({"o": by_day(df.open).first(), "h": by_day(df.high).max(), "l": by_day(df.low).min(),
                          "c": by_day(c).last(), "e": by_day(df.expiry).last()})
    pv = daily.shift()
    same = (daily.e == pv.e) | (daily.e.isna() & pv.e.isna())     # a roll is not a gap
    onto = lambda s: pd.Series(s.reindex(day).to_numpy(), index=df.index)
    sd_day = onto(by_day(rv_wk).last().shift()) * np.sqrt(DAY)
    f["price_gap"] = onto(np.log(daily.o / pv.c).where(same)) / sd_day
    f["price_gap_filled"] = np.log(c / onto(pv.c.where(same))) / sd_day
    f["price_vs_prev_high"] = np.log(c / onto(pv.h.where(same))) / sd_day
    f["price_vs_prev_low"] = np.log(c / onto(pv.l.where(same))) / sd_day
    sign = np.sign(r)
    run = sign.groupby((sign != sign.shift()).cumsum()).cumcount() + 1
    f["price_streak"] = (run * sign).clip(-8, 8)

    # ---- volatility behaviour
    for w in (3, 6, 12, 24):
        rv = np.sqrt((r ** 2).rolling(w).mean())
        f[f"vol_ratio_{w}"] = rv / rv_day.replace(0, np.nan)
        f[f"vol_atr_ratio_{w}"] = b["tr"].rolling(w).mean() / b["tr"].rolling(DAY, min_periods=DAY // 2).mean()
    f["vol_day_vs_week"] = rv_day / rv_wk
    f["vol_level"] = rv_wk * np.sqrt(252 * DAY)
    f["vol_rank"] = rv_day.rolling(20 * DAY, min_periods=5 * DAY).rank(pct=True)
    f["vol_of_vol"] = _z(np.log(rv_day.replace(0, np.nan)).diff().abs().rolling(12).mean(), 5 * DAY)
    park = np.sqrt((np.log(df.high / df.low) ** 2).rolling(DAY, min_periods=DAY // 2).mean() / (4 * np.log(2)))
    f["vol_parkinson_ratio"] = park / rv_day
    f["vol_shock"] = r.abs() / rv_day
    f["vol_shocks_12"] = (r.abs() > 2 * rv_day).astype(float).rolling(12).sum()
    neg, pos = (r.clip(upper=0) ** 2).rolling(24).sum(), (r.clip(lower=0) ** 2).rolling(24).sum()
    f["vol_downside_share"] = neg / (neg + pos).replace(0, np.nan)
    f["vol_autocorr"] = (r * r.shift()).rolling(DAY, min_periods=DAY // 2).mean() / rv_day ** 2
    f["vol_cluster"] = r.abs().rolling(DAY, min_periods=DAY // 2).corr(r.abs().shift())
    x = (r ** 2 / rv_wk ** 2 - 1).clip(-1, 9)
    f["vol_cusum"] = x.rolling(36).sum() / 6                        # recent shift in variance
    f["vol_variance_ratio"] = (r.rolling(6).sum() ** 2).rolling(DAY, min_periods=DAY // 2).mean() / (6 * rv_day ** 2)

    # ---- volume behaviour
    if df.volume.notna().any():
        lv = _tod_ratio(df.volume, slot)
        f["volume_tod"] = lv
        for w in (3, 6, 12):
            f[f"volume_tod_{w}"] = lv.rolling(w).mean()
            f[f"volume_trend_{w}"] = np.log(lv.rolling(w).mean() / lv.shift(w).rolling(w).mean())
            up = df.volume.where(r > 0, 0).rolling(w).sum()
            f[f"volume_up_share_{w}"] = up / df.volume.rolling(w).sum().replace(0, np.nan)
            f[f"volume_price_corr_{w * 2}"] = r.rolling(w * 2).corr(np.log(lv.replace(0, np.nan)))
        f["volume_spike"] = _z(np.log(df.volume.replace(0, np.nan)), DAY)
        f["volume_per_move"] = _z(np.log(lv.replace(0, np.nan)) - np.log(r.abs() / rv_day + .1), DAY)
        f["volume_day_pace"] = by_day(df.volume).cumsum() / _cum_base(df.volume, day, slot)
        f["volume_dryup"] = lv.rolling(3).mean() / lv.rolling(24).max()

    # ---- derivatives positioning
    if df.oi.notna().any():
        new_contract = df.expiry.ne(df.expiry.shift())
        oi_step = np.log(df.oi.replace(0, np.nan)).diff().where(~new_contract)
        sd_oi = oi_step.rolling(5 * DAY, min_periods=DAY).std()
        for w in (1, 3, 6, 12, 24):
            f[f"oi_change_{w}"] = oi_step.rolling(w).sum() / (sd_oi * np.sqrt(w))
        for w in (6, 12):
            f[f"oi_price_agree_{w}"] = f[f"oi_change_{w}"] * f[f"price_ret_{w}"]
        day_oi = by_day(oi_step.fillna(0)).cumsum()
        f["oi_day_change"] = day_oi / (sd_oi * np.sqrt(DAY))
        f["oi_per_volume"] = _z(oi_step.abs().rolling(6).sum() / df.volume.rolling(6).sum().replace(0, np.nan), DAY)
    if df.spot.notna().any():
        dte = (pd.to_datetime(df.expiry) - day).dt.days if df.expiry.notna().any() else pd.Series(15, index=df.index)
        basis = np.log(c / df.spot)
        excess = basis - .065 * dte.to_numpy() / 365
        f["oi_basis"] = _z(excess, 5 * DAY)
        f["oi_basis_change_6"] = excess.diff(6).where(bar_no >= 6) / excess.rolling(5 * DAY, min_periods=DAY).std()
    if df.expiry.notna().any():
        f["oi_days_to_expiry"] = pd.Series((pd.to_datetime(df.expiry) - day).dt.days.to_numpy(float), index=df.index)

    # ---- options behaviour: last snapshot known at bar close, at most 20 minutes old
    if len(ds.chain):
        at_close = pd.DataFrame({"close_ts": df.index + BAR}, index=df.index)
        ch = pd.merge_asof(at_close, ds.chain.reset_index(names="snap"), left_on="close_ts", right_on="snap",
                           direction="backward", tolerance=pd.Timedelta(minutes=20)).set_index(df.index)
        rv_ann = rv_day * np.sqrt(252 * DAY)
        f["opt_iv_rank"] = ch.atm_iv.rolling(20 * DAY, min_periods=5 * DAY).rank(pct=True)
        f["opt_iv_vs_realised"] = ch.atm_iv / rv_ann.replace(0, np.nan)
        f["opt_term"] = ch.atm_iv_next / ch.atm_iv - 1
        f["opt_skew"], f["opt_smile"] = ch["skew"], ch["smile"]
        f["opt_skew_z"] = _z(ch["skew"], 5 * DAY)
        f["opt_pcr_oi"], f["opt_pcr_vol"] = ch.pcr_oi, ch.pcr_vol
        f["opt_pcr_z"] = _z(ch.pcr_oi, 5 * DAY)
        f["opt_wall_up"], f["opt_wall_down"] = ch.oi_wall_up, ch.oi_wall_down
        f["opt_spread"], f["opt_dte"] = ch.spread_pct, ch.dte
        for w in (6, 12, 24):
            ok = bar_no >= w
            f[f"opt_iv_change_{w}"] = (np.log(ch.atm_iv).diff(w)).where(ok)
            f[f"opt_skew_change_{w}"] = ch["skew"].diff(w).where(ok)
            f[f"opt_pcr_change_{w}"] = ch.pcr_oi.diff(w).where(ok)
            f[f"opt_ce_oi_change_{w}"] = np.log(ch.ce_oi.replace(0, np.nan)).diff(w).where(ok)
            f[f"opt_pe_oi_change_{w}"] = np.log(ch.pe_oi.replace(0, np.nan)).diff(w).where(ok)
        # Greeks of the at-the-money straddle, per unit of index
        t = (ch.dte / 365).clip(lower=1e-4)
        f["opt_gamma"] = np.log(1 / (ch.atm_iv * np.sqrt(t)))
        f["opt_theta_vs_move"] = (ch.straddle / (2 * ch.dte.clip(lower=.05))) / (rv_day * np.sqrt(DAY))
        f["opt_vega"] = np.sqrt(t)

    # ---- market relationships
    if len(ds.peer):
        pr = _base(ds.peer)["r"].reindex(df.index)
        psd = np.sqrt((pr ** 2).rolling(DAY, min_periods=DAY // 2).mean())
        cov = (r * pr).rolling(DAY, min_periods=DAY // 2).mean()
        beta = cov / (psd ** 2).replace(0, np.nan)
        f["rel_corr"] = cov / (rv_day * psd).replace(0, np.nan)
        f["rel_beta"] = beta
        f["rel_corr_change"] = f["rel_corr"].diff(24)
        for w in (1, 3, 6, 12, 24):
            ok = bar_no >= w - 1
            peer_w = pr.rolling(w).sum().where(ok)
            f[f"rel_peer_ret_{w}"] = peer_w / (psd * np.sqrt(w))
            f[f"rel_gap_{w}"] = (beta * peer_w - r.rolling(w).sum()).where(ok) / (rv_day * np.sqrt(w))
        for k in (1, 2, 3):
            f[f"rel_lead_{k}"] = (pr.shift(k) * r).rolling(DAY, min_periods=DAY // 2).mean() / (rv_day * psd)
        f["rel_vol_ratio"] = rv_day / psd.replace(0, np.nan)
        if ds.peer.oi.notna().any():
            po = np.log(ds.peer.oi.replace(0, np.nan)).diff().where(ds.peer.expiry.eq(ds.peer.expiry.shift())).reindex(df.index)
            f["rel_peer_oi_6"] = po.rolling(6).sum() / (po.rolling(5 * DAY, min_periods=DAY).std() * np.sqrt(6))

    # ---- session timing
    f["time_of_day"] = pd.Series(slot / (DAY - 1), index=df.index)
    f["time_weekday"] = pd.Series(df.index.dayofweek.to_numpy(float), index=df.index)

    out = pd.DataFrame(f, index=df.index).replace([np.inf, -np.inf], np.nan).astype(float)
    return out.loc[:, out.notna().any()]


def _cum_base(vol, day, slot):
    cum = vol.groupby(day).cumsum()
    return cum.groupby(slot).transform(lambda x: x.shift(1).rolling(10, min_periods=5).mean()).replace(0, np.nan)


def audit_lookahead(ds: Dataset, full: pd.DataFrame, points: int = 12, seed: int = 0) -> dict:
    """Recompute features with all later data deleted, at random moments, and compare.

    A feature that changes was using the future. It is named here and dropped from the search.
    """
    rng = np.random.default_rng(seed)
    idx = full.index[min(len(full) // 3, WARMUP_SESSIONS * DAY):]
    leaking: dict[str, int] = {}
    picks = rng.choice(len(idx), size=min(points, len(idx)), replace=False)
    for ts in idx[np.sort(picks)]:
        cut = ds.upto(ts)
        now = compute(cut).iloc[-1].reindex(full.columns)
        then = full.loc[ts]
        same = (now.isna() & then.isna()) | ((now - then).abs() <= 1e-6 * (1 + then.abs()))
        for name in full.columns[~same.to_numpy()]:
            leaking[name] = leaking.get(name, 0) + 1
    return {"moments_checked": int(len(picks)), "features_checked": int(full.shape[1]), "leaking": leaking}

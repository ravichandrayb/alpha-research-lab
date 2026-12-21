"""Option maths: Black-76 pricing, implied volatility, and per-snapshot chain summaries."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtr

RATE = 0.065
MINUTES_PER_YEAR = 365 * 24 * 60
METRICS = ["atm_iv", "atm_iv_next", "skew", "smile", "pcr_oi", "pcr_vol", "ce_oi", "pe_oi", "oi_wall_up",
           "oi_wall_down", "straddle", "spread_pct", "dte"]


def black76(fwd, strike, t, vol, is_call, rate=RATE):
    fwd, strike, t, vol = (np.asarray(x, float) for x in (fwd, strike, t, vol))
    sd = np.maximum(vol * np.sqrt(np.maximum(t, 1e-9)), 1e-9)
    d1 = np.log(fwd / strike) / sd + sd / 2
    d2 = d1 - sd
    sign = np.where(is_call, 1.0, -1.0)
    return np.exp(-rate * t) * sign * (fwd * ndtr(sign * d1) - strike * ndtr(sign * d2))


def implied_vol(price, fwd, strike, t, is_call, rate=RATE):
    """Vectorised bisection. NaN where the price is outside no-arbitrage bounds."""
    price, fwd, strike, t = (np.asarray(x, float) for x in (price, fwd, strike, t))
    is_call = np.asarray(is_call, bool)
    lo, hi = np.full(price.shape, 0.005), np.full(price.shape, 3.0)
    ok = (price > black76(fwd, strike, t, lo, is_call, rate)) & (price < black76(fwd, strike, t, hi, is_call, rate)) & (t > 0)
    for _ in range(45):
        mid = (lo + hi) / 2
        low = black76(fwd, strike, t, mid, is_call, rate) < price
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    return np.where(ok, (lo + hi) / 2, np.nan)


def mid_price(df: pd.DataFrame) -> pd.Series:
    mid = (df.bid + df.ask) / 2
    return mid.where((df.bid > 0) & (df.ask > 0), df.ltp)


def years_to_expiry(ts: pd.Series, expiry: pd.Series) -> pd.Series:
    close = pd.to_datetime(expiry) + pd.Timedelta(hours=15, minutes=30)
    return (close - ts).dt.total_seconds() / 60 / MINUTES_PER_YEAR


def chain_metrics(snaps: pd.DataFrame, fut: pd.DataFrame) -> pd.DataFrame:
    """Collapse each chain snapshot to one row of summary measures.

    The reference price is the last futures bar that had fully closed at snapshot time.
    """
    empty = pd.DataFrame(columns=METRICS, index=pd.DatetimeIndex([], name="ts"), dtype=float)
    if snaps.empty:
        return empty
    ref = pd.DataFrame({"known_at": fut.index + pd.Timedelta(minutes=5), "ref": fut["close"].to_numpy()})
    df = pd.merge_asof(snaps.sort_values("ts"), ref, left_on="ts", right_on="known_at", direction="backward",
                       tolerance=pd.Timedelta(minutes=20))
    df["t"] = years_to_expiry(df.ts, df.expiry)
    df = df[(df.t > 0) & df.ref.notna()].copy()
    if df.empty:
        return empty
    df["mid"] = mid_price(df)
    df["call"] = df.right == "CE"

    # Forward from put-call parity at the strike nearest the reference, per snapshot and expiry.
    p = df.pivot_table(index=["ts", "expiry", "strike"], columns="right", values="mid").reindex(columns=["CE", "PE"]).dropna()
    p = p.reset_index().merge(df.drop_duplicates(["ts", "expiry"])[["ts", "expiry", "ref", "t"]], on=["ts", "expiry"])
    p["dist"] = (p.strike - p.ref).abs()
    p = p.sort_values("dist").drop_duplicates(["ts", "expiry"])
    p["fwd"] = p.strike + np.exp(RATE * p.t) * (p.CE - p.PE)
    df = df.merge(p[["ts", "expiry", "fwd"]], on=["ts", "expiry"], how="left")
    df["fwd"] = df.fwd.fillna(df.ref)

    calc = implied_vol(df.mid, df.fwd, df.strike, df.t, df.call)
    given = df.iv.where(df.iv < 3, df.iv / 100)        # accept 14.2 or 0.142
    df["vol"] = given.fillna(pd.Series(calc, index=df.index))
    df["m"] = np.log(df.strike / df.fwd)
    df["rank"] = df.groupby("ts")["t"].rank(method="dense")
    df["otm"] = np.where(df.call, df.m >= 0, df.m < 0)

    near = df[df["rank"] == 1]
    atm_sd = near.assign(d=near.m.abs()).sort_values("d").groupby("ts").head(2).groupby("ts")["vol"].mean()
    out = pd.DataFrame({"atm_iv": atm_sd})
    nxt = df[df["rank"] == 2]
    out["atm_iv_next"] = nxt.assign(d=nxt.m.abs()).sort_values("d").groupby("ts").head(2).groupby("ts")["vol"].mean()

    # Wings one standard deviation out, so the measure means the same thing on any day.
    sd = near.ts.map(atm_sd) * np.sqrt(near.t)
    x = near.assign(x=near.m / sd)
    x = x[x.otm]
    put = x[x.x < 0].assign(d=(x.x + 1).abs()).sort_values("d").drop_duplicates("ts").set_index("ts")["vol"]
    call = x[x.x >= 0].assign(d=(x.x - 1).abs()).sort_values("d").drop_duplicates("ts").set_index("ts")["vol"]
    out["skew"] = (put - call) / atm_sd
    out["smile"] = (put + call) / (2 * atm_sd) - 1

    tot = near.pivot_table(index="ts", columns="right", values=["oi", "volume"], aggfunc="sum")
    get = lambda a, b: tot[(a, b)] if (a, b) in tot else pd.Series(np.nan, index=tot.index)
    out["ce_oi"], out["pe_oi"] = get("oi", "CE"), get("oi", "PE")
    out["pcr_oi"] = out.pe_oi / out.ce_oi.replace(0, np.nan)
    out["pcr_vol"] = get("volume", "PE") / get("volume", "CE").replace(0, np.nan)
    oi = near[near.oi.notna()].sort_values("oi", ascending=False)
    out["oi_wall_up"] = oi[oi.call].drop_duplicates("ts").set_index("ts")["m"] / (atm_sd * np.sqrt(near.drop_duplicates("ts").set_index("ts")["t"]))
    out["oi_wall_down"] = oi[~oi.call].drop_duplicates("ts").set_index("ts")["m"] / (atm_sd * np.sqrt(near.drop_duplicates("ts").set_index("ts")["t"]))
    atm_strike = near.assign(d=near.m.abs()).sort_values("d").drop_duplicates("ts")[["ts", "strike"]]
    st = near.merge(atm_strike, on=["ts", "strike"])
    out["straddle"] = st.groupby("ts")["mid"].sum() / near.drop_duplicates("ts").set_index("ts")["fwd"]
    out["spread_pct"] = ((st.ask - st.bid) / st.mid).groupby(st.ts).mean()
    out["dte"] = near.drop_duplicates("ts").set_index("ts")["t"] * 365
    return out.reindex(columns=METRICS).astype(float).sort_index()

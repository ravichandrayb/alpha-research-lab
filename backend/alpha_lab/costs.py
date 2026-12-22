"""Indian F&O charges, dated, plus slippage.

Rates checked December 2026 against zerodha.com/charges. Rows before October 2024 are
approximate. Update SCHEDULE when NSE or the Finance Act changes a rate.
"""
from __future__ import annotations

from datetime import date

# effective from, futures STT (sell), option STT (sell premium), futures txn, option txn (premium)
# Rows before October 2024 are approximate for exchange fees; STT follows the Finance Acts.
SCHEDULE = [
    (date(2000, 1, 1), 0.0001, 0.00017, 0.000019, 0.0005),
    (date(2016, 6, 1), 0.0001, 0.0005, 0.000019, 0.0005),
    (date(2023, 4, 1), 0.000125, 0.000625, 0.0000188, 0.000495),
    (date(2024, 10, 1), 0.0002, 0.0010, 0.0000183, 0.0003553),
    (date(2026, 4, 1), 0.0005, 0.0015, 0.0000183, 0.0003553),
]
SEBI = 0.000001
STT_EXERCISE = 0.00125   # on the intrinsic value of an option exercised at expiry (paid by the holder)
STAMP_FUT = 0.00002      # buy side
STAMP_OPT = 0.00003      # buy side
GST = 0.18
BROKERAGE = 20.0
BROKERAGE_FUT_PCT = 0.0003

# Lot sizes by trade date (the contract's own lot size applies around a change-over).
LOTS = {
    "NIFTY": [(date(2000, 1, 1), 75), (date(2021, 7, 29), 50), (date(2024, 4, 26), 25), (date(2025, 1, 1), 75), (date(2026, 1, 1), 65)],
    "BANKNIFTY": [(date(2000, 1, 1), 15), (date(2025, 1, 1), 30), (date(2025, 7, 1), 35), (date(2026, 1, 1), 30)],
    "FINNIFTY": [(date(2000, 1, 1), 40), (date(2024, 4, 26), 25), (date(2025, 1, 1), 65), (date(2026, 1, 1), 60)],
}


def _at(table, on: date):
    row = table[0]
    for r in table:
        if r[0] <= on:
            row = r
    return row


# A contract keeps the lot size it was listed with, so for options the expiry decides. NIFTY, from NSE's
# circulars: 75 until the July 2021 monthly expiry (29 Jul 2021) and August 2021 weeklies; 25 for expiries
# from 2 May 2024; 75 for expiries after 26 Dec 2024; 65 for expiries after 30 Dec 2025.
LOTS_BY_EXPIRY = {
    "NIFTY": [(date(2000, 1, 1), 75), (date(2021, 7, 29), 50), (date(2024, 5, 2), 25), (date(2024, 12, 27), 75), (date(2025, 12, 31), 65)],
}


def lot_size(symbol: str, on: date) -> int:
    return _at(LOTS[symbol], on)[1]


def lot_size_for_expiry(symbol: str, expiry: date) -> int:
    """The lot size of a contract, by its expiry where the change-over dates are known."""
    table = LOTS_BY_EXPIRY.get(symbol)
    return _at(table, expiry)[1] if table else lot_size(symbol, expiry)


def futures_round_trip(price: float, qty: int, on: date) -> float:
    """Rupee charges for one buy plus one sell, excluding slippage."""
    _, stt, _, txn, _ = _at(SCHEDULE, on)
    turnover = price * qty
    brokerage = 2 * min(BROKERAGE, turnover * BROKERAGE_FUT_PCT)
    exch, sebi = 2 * turnover * txn, 2 * turnover * SEBI
    return brokerage + turnover * stt + exch + sebi + turnover * STAMP_FUT + GST * (brokerage + exch + sebi)


def futures_breakdown(price: float, symbol: str, on: date, lots: int = 1, slippage_bps: float = 1.0) -> dict:
    """Each part of a futures round trip, in basis points of notional. `slippage_bps` is per side
    and stands for half the bid-ask spread plus market impact; it is an assumption unless measured."""
    _, stt, _, txn, _ = _at(SCHEDULE, on)
    qty = lot_size(symbol, on) * lots
    turnover = price * qty
    brokerage = 2 * min(BROKERAGE, turnover * BROKERAGE_FUT_PCT)
    exch, sebi = 2 * turnover * txn, 2 * turnover * SEBI
    parts = {"stt": turnover * stt, "exchange": exch, "brokerage": brokerage, "gst": GST * (brokerage + exch + sebi),
             "stamp": turnover * STAMP_FUT, "sebi": sebi}
    out = {k: v / turnover * 1e4 for k, v in parts.items()}
    out["slippage"] = 2 * slippage_bps
    out["statutory"] = out["stt"] + out["exchange"] + out["gst"] + out["stamp"] + out["sebi"]
    out["total"] = out["statutory"] + out["brokerage"] + out["slippage"]
    out.update(price=price, qty=qty, stt_rate=stt, on=on.isoformat())
    return out


def option_round_trip_bps(premium: float, half_spread: float, spot: float, delta: float, symbol: str, on: date) -> dict:
    """What the same directional exposure costs through one at-the-money option bought and sold,
    in basis points of the index exposure it gives (premium times delta, per unit of index)."""
    qty = lot_size(symbol, on)
    charges = option_order_cost(premium, qty, "BUY", on) + option_order_cost(premium, qty, "SELL", on)
    spread = 2 * half_spread * qty
    exposure = delta * spot * qty
    return {"charges": charges / exposure * 1e4, "spread": spread / exposure * 1e4,
            "total": (charges + spread) / exposure * 1e4, "premium": premium, "delta": delta}


def futures_cost_bps(price: float, symbol: str, on: date, lots: int = 1, slippage_bps: float = 1.0) -> float:
    """Round-trip charges plus slippage, in basis points of notional."""
    qty = lot_size(symbol, on) * lots
    return futures_round_trip(price, qty, on) / (price * qty) * 1e4 + 2 * slippage_bps


def option_order_breakdown(premium: float, qty: int, side: str, on: date) -> dict:
    """Each rupee charge on one option order. The bid-ask spread is in the fill price, not here."""
    _, _, stt, _, txn = _at(SCHEDULE, on)
    turnover = premium * qty
    exch, sebi = turnover * txn, turnover * SEBI
    return {"brokerage": BROKERAGE, "gst_on_brokerage": GST * BROKERAGE, "exchange": exch, "sebi": sebi,
            "gst_on_fees": GST * (exch + sebi), "stt": turnover * stt if side == "SELL" else 0.0,
            "stamp": turnover * STAMP_OPT if side == "BUY" else 0.0}


def option_order_cost(premium: float, qty: int, side: str, on: date) -> float:
    """Rupee charges for one option order. The bid-ask spread is in the fill price, not here."""
    return sum(option_order_breakdown(premium, qty, side, on).values())

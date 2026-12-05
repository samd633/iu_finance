"""Repairs to FMP's daily price histories.

Price levels (the "full" closes, which set market caps and every valuation
metric): FMP lists spin-offs among a company's splits as odd ratios (Abbott's
5000:2399 for the AbbVie spin-off) and divides the closes before them by the
ratio, as if they were splits. The statements' share counts are only adjusted
for real splits, so before a spin-off the market cap came out too low by the
ratio (Abbott before 2013 at 1/2.08 of its value, Corteva before its 2026
spin-off at 1/6.7). price_factors undoes the spin-off part of every entry the
closes were adjusted for and keeps the real-split part.

A few histories are wrong in other ways: splits FMP's prices miss although the
share counts are restated for them (Frontier's 1-for-15 in 2017, R.R.
Donnelley's 1-for-3 in 2016), and Aetna's closes, which are half the actual
ones throughout. These are in MISSING_SPLITS and PRICE_FACTORS.

Total returns (the dividend-adjusted closes): at some spin-offs and special
dividends FMP's adjusted close jumps although the stock barely moved
(Mondelez +105% at the Kraft spin-off, Danaher +61% at Fortive's, Baker Hughes
+63% at the GE merger), which inflates every one-year return across the date.
repair_adjusted takes the full close's return on those days instead.
"""
import numpy as np
import pandas as pd

# Ratios counted as real splits: n:1 and 1:n, and these (within SPLIT_TOL).
SPLIT_RATIOS = sorted({float(n) for n in range(1, 101)} | {1 / n for n in range(2, 101)}
                      | {r for p, q in [(3, 2), (5, 2), (4, 3), (5, 3), (5, 4)] for r in (p / q, q / p)})
SPLIT_TOL = 0.01

# Entries combining a reverse split with a spin-off, or splits with an odd ratio: their real-split part.
SPLIT_PARTS = {
    ("DD", "2019-06-03"): 1 / 3,    # DowDuPont 1-for-3 and the Corteva spin-off
    ("HLT", "2017-01-04"): 1 / 3,   # Hilton 1-for-3 and the Park / Hilton Grand Vacations spin-offs
    ("LDOS", "2013-09-30"): 1 / 4,  # SAIC 1-for-4 and the new SAIC's spin-off
    ("MSI", "2011-01-04"): 1 / 7,   # Motorola 1-for-7 and the Motorola Mobility spin-off
    ("WBD", "2014-08-07"): 1.957,   # Discovery's Class C share dividend: a 2-for-1 split, not a spin-off
}
# Entries to leave alone: the closes before them are another company's.
KEEP_ENTRIES = {("MTCH", "2020-07-01")}  # Match Group before its IAC separation

# Splits missing from FMP's closes (both full and adjusted), as (date, ratio):
# closes before the date are multiplied by 1 / ratio.
MISSING_SPLITS = {
    "FTR": [("2017-07-10", 1 / 15)],  # Frontier 1-for-15
    "RRD": [("2016-10-03", 1 / 3)],   # R.R. Donnelley 1-for-3 (with the LSC and Donnelley Financial spin-offs)
}
# Factors for whole histories of full closes.
PRICE_FACTORS = {"AET": 2.0}  # Aetna: FMP's closes are half the actual ones

BAD_JUMP = 0.15  # an adjusted close rising this much more than the full close in a day is wrong


def _split_part(ticker: str, date: str, ratio: float) -> float:
    """The real-split part of a FMP split entry: the ratio itself for a split, 1 for a spin-off."""
    if (ticker, date) in SPLIT_PARTS:
        return SPLIT_PARTS[(ticker, date)]
    if any(abs(ratio / r - 1) < SPLIT_TOL for r in SPLIT_RATIOS):
        return ratio
    # A spin-off lowers the closes before it (ratio > 1). A lower odd ratio is a share
    # conversion in a merger (Charter's 0.9042 for Time Warner Cable), which is kept.
    return 1.0 if ratio > 1 else ratio


def price_factors(ticker: str, close: pd.Series, splits: list[dict]) -> tuple[pd.Series, list[dict]]:
    """Factors for the full closes (see the module docstring) and a log like statement_repair's.

    An entry counts only if the closes were adjusted for it, i.e. they move less across its
    date than the ratio would make them (the Citrix and Kellogg spin-offs are not in them)."""
    factors = pd.Series(PRICE_FACTORS.get(ticker, 1.0), index=close.index)
    log = []
    close = close[close > 0].dropna()
    for entry in splits:
        date = entry["date"]
        ratio = entry["numerator"] / entry["denominator"]
        before, after = close[close.index < date], close[close.index >= date]
        if (ticker, date) in KEEP_ENTRIES or not len(before) or not len(after):
            continue
        jump = after.iloc[0] / before.iloc[-1]
        if abs(np.log(jump)) >= abs(np.log(jump * ratio)):
            continue  # not applied to the closes
        factor = ratio / _split_part(ticker, date, ratio)
        if abs(np.log(factor)) < 0.005:
            continue
        factors[factors.index < date] *= factor
        log.append({"statement": "price", "period_end": date,
                    "repair": f"closes before x{factor:.3f} (FMP split entry "
                              f"{entry['numerator']}:{entry['denominator']} is a spin-off)"})
    for date, ratio in MISSING_SPLITS.get(ticker, []):
        factors[factors.index < date] /= ratio
        log.append({"statement": "price", "period_end": date,
                    "repair": f"closes before x{1 / ratio:g} (split missing from FMP's closes)"})
    if ticker in PRICE_FACTORS:
        log.append({"statement": "price", "period_end": str(close.index.min().date()),
                    "repair": f"all closes x{PRICE_FACTORS[ticker]:g}"})
    return factors, log


def repair_adjusted(ticker: str, adjusted: pd.Series, close: pd.Series) -> tuple[pd.Series, list[dict]]:
    """Dividend-adjusted closes with bad one-day jumps (see the module docstring) replaced by
    the full close's return, and with MISSING_SPLITS applied; a log like statement_repair's."""
    log = []
    both = pd.concat([adjusted, close], axis=1, keys=["adj", "full"]).dropna()
    both = both[(both > 0).all(axis=1)]
    adj_ret, full_ret = both["adj"].pct_change(), both["full"].pct_change()
    factors = pd.Series(1.0, index=adjusted.index)
    for date in both.index[(adj_ret > BAD_JUMP) & (adj_ret - full_ret > BAD_JUMP)]:
        factor = (1 + adj_ret[date]) / (1 + full_ret[date])
        factors[factors.index < date] *= factor
        log.append({"statement": "price", "period_end": str(date.date()),
                    "repair": f"adjusted close rose {adj_ret[date]:.0%}, the close {full_ret[date]:.0%}; "
                              f"adjusted closes before x{factor:.3f}"})
    for date, ratio in MISSING_SPLITS.get(ticker, []):
        factors[factors.index < date] /= ratio
    return adjusted * factors, log

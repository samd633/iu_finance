"""
Repairs quarterly income and cash flow statements where FMP's figure isn't the
quarter's own. The trailing-twelve-month sums in fmp_call add four quarters, so
one bad quarter puts up to four rows (and five-year averages for years) wrong.

FMP's errors come from filings that report year-to-date figures. Every complete
fiscal year is compared with the annual statement, and changed only if most of
the statement's lines show the same error, so restated annual figures (spin-offs,
discontinued operations) don't trigger a repair:

  - A quarter holds the year-to-date total (Whole Foods' Q2 revenue in every
    year): it and the later quarters already add up to the year. The earlier
    quarters are subtracted from it.
  - A quarter can't be right and the year doesn't add up: revenue per day far out
    of line with the quarters around it, or negative depreciation because a whole
    prior year was subtracted (Whole Foods' Q1 cash flow). It is replaced by
    what the other quarters leave of the annual figure. Two such quarters share
    it by length (income statement) or revenue (cash flow).
  - A quarter is year-to-date and Q4 is forced to make the year add up (Costco's
    cash flow for fiscal 2014). Found from depreciation: negative in Q4, and in
    line with revenue once the quarters are shifted back.

A repair is dropped if the quarters it leaves still look wrong. Balance sheets
are snapshots and need no repair.

Share counts are repaired too (repair_shares): FMP adjusts prices for splits but
not every quarter's shares (Walmart's are a third of the right figure in four
quarters), which puts market value and per-share figures off by the split.

Lines that can only have one sign are checked quarter by quarter (repair_signs):
capital spending and dividends paid are outflows, stock-based compensation is an
expense. FMP derives a fourth quarter as the year less the first three, and where
the year's line isn't the same as the quarters' the result can flip (NXP's capital
spending: +$787M in 2023Q4). Such a quarter takes a related line with the right
sign if FMP has one, otherwise the average of the quarters on either side.

Balance sheets that don't add up are dropped (check_balance_sheets): total assets
of zero (Reynolds American for six quarters, Amcor's whole 2019Q1 record), or
assets that don't match liabilities plus equity, or far off both neighboring
quarters (E*TRADE's 2019Q4 assets: $4.0B for $61.4B).
"""
import numpy as np
import pandas as pd

# Not flows that add up over a year.
_NOT_FLOWS = {"fiscalYear", "cik", "cashAtBeginningOfPeriod", "cashAtEndOfPeriod", "netChangeInCash",
              "eps", "epsDiluted", "weightedAverageShsOut", "weightedAverageShsOutDil"}
REV, DA, SHARES = "revenue", "depreciationAndAmortization", "weightedAverageShsOutDil"

MIN_LINES = 4               # lines that must show the error ...
MIN_SHARE = 0.4             # ... and their share of the statement's lines (real cases and chance hits are far apart)
LINE_TOL = 0.02             # a sum matches the annual line within 2% of it ...
SCALE_TOL = 0.0005          # ... or 0.05% of the statement's largest line
NORMAL_REVENUE = (0.3, 2.5) # a quarter's revenue per day / the median of the nine quarters around it
REPLACED_REVENUE = (0.5, 2) # the same for a quarter after it was replaced
NEGATIVE_DA = -0.1          # depreciation below -10% of the year's can't be right
DA_FIT = 0.15               # max gap between a quarter's shares of the year's depreciation and revenue
HALF_YEAR_DAYS = (175, 190) # gap between the reports of a company that reports every six months
HALF_YEAR_RUN = 4           # such gaps in a row (fewer is a missing quarter)

# Splits missing from some of FMP's quarterly share counts: what to multiply those quarters by. Found by scanning
# every company for jumps in shares that match its splits; a jump can also be a merger, so this isn't automatic.
SHARE_FACTORS = {
    "CELG": (2,),       # before June 2014
    "GM":   (3,),       # before September 2010, except one quarter
    "RAI":  (2, 4, 8),  # before September 2015, December 2009 and September 2006
    "SRE":  (2,),       # most quarters before September 2012
    "WFM":  (2, 4),     # before July 2013 and January 2006
    "WMT":  (3,),       # October 2014, April to October 2016
    "WRB":  (1.5,),     # before September 2013
}
SHARE_OUTLIER = 1.45        # up to two quarters this far above or below both neighbors are wrong ...
SHARE_LEVEL = 1.2           # ... if the neighbors are this close to each other

YEAR_DAYS = (350, 380)      # fiscal years of another length (transition periods) are left alone


def _years(quarters: pd.DataFrame, annual: pd.DataFrame):
    """(annual row, labels of its four quarters in order, their lengths in days) for every
    complete, normal-length fiscal year."""
    q_dates, a_dates = pd.to_datetime(quarters["date"]), pd.to_datetime(annual["date"]).sort_values()
    previous = None
    for i, end in a_dates.items():
        length = (end - previous).days if previous is not None else 365
        start, previous = end - pd.Timedelta(days=length), end
        q = q_dates[(q_dates <= end + pd.Timedelta(days=10)) & (q_dates > end - pd.Timedelta(days=355))].sort_values()
        if len(q) == 4 and YEAR_DAYS[0] <= length <= YEAR_DAYS[1]:
            days = np.diff(np.array([start, *q], dtype="datetime64[D]")).astype(float)
            if (days > 60).all():
                yield annual.loc[i], q.index, days


def _repair_year(w: np.ndarray, a: np.ndarray, key: int, weight: np.ndarray, usual: np.ndarray | None
                 ) -> tuple[np.ndarray | None, str, bool]:
    """Repaired copy of `w` (4 quarters x lines) given the annual lines `a` (None if nothing to repair),
    what was done, and whether a quarter was replaced outright.

    key: position of the line that tells whether a quarter is right - revenue on the income statement
    (weight = the quarters' days, usual = revenue per day around them), depreciation on the cash flow
    statement (weight = the quarters' revenue, usual = None)."""
    income = usual is not None
    share = weight / weight.sum()
    scale = np.abs(a).max()
    used = np.abs(a) > 0.002 * scale
    tol = np.maximum(LINE_TOL * np.abs(a), SCALE_TOL * scale)
    adds_up = np.abs(w.sum(0) - a) <= tol
    tail = {j: ~adds_up & (np.abs(w[j:].sum(0) - a) <= tol) for j in (1, 2, 3)}  # year-to-date at j

    def widespread(lines):
        n = (lines & used).sum()
        return n >= MIN_LINES and n >= MIN_SHARE * used.sum()

    def misfit(x):
        return np.abs(x[:, key] / a[key] - share).max() if a[key] > 0 else np.inf

    def in_line(x, limits=NORMAL_REVENUE):
        ratio = x[:, key] / weight / usual
        return (ratio >= limits[0]) & (ratio <= limits[1])

    def normal(x):
        return in_line(x).all() if income else misfit(x) <= DA_FIT

    broken = []
    if a[key] > 0 and not adds_up[key] and widespread(~adds_up):
        broken = list(np.flatnonzero(~in_line(w) if income else w[:, key] / a[key] < NEGATIVE_DA))
    ytd = max((j for j in tail if widespread(tail[j])), key=lambda j: (tail[j] & used).sum(), default=None)

    out = w.copy()
    if broken:
        if len(broken) > 2:
            return None, "", False
        extra = set()
        for c in np.flatnonzero(~adds_up):
            # The line may also be year-to-date in a quarter after the broken ones.
            also = next((j for j in (1, 2, 3) if j > max(broken) and tail[j][c]), None)
            bad = broken + ([also] if also is not None else [])
            if also is not None and used[c]:
                extra.add(also)
            out[bad, c] = (a[c] - np.delete(w[:, c], bad).sum()) * weight[bad] / weight[bad].sum()
        what = "+".join(f"Q{j + 1}" for j in broken) + " replaced by the rest of the year"
        if extra:
            what += ", year-to-date " + "/".join(f"Q{j + 1}" for j in sorted(extra)) + " split"
        ok = normal(out) and (not income or in_line(out, REPLACED_REVENUE)[broken].all())
        return (out, what, True) if ok else (None, "", False)
    if ytd is not None and not (income and a[key] <= 0):
        fix = tail[ytd] & (np.abs(a) > 0)
        out[ytd, fix] -= w[:ytd, fix].sum(0)
        what = f"Q{ytd + 1} was year-to-date"
        if ytd == 2:
            # Q2 may be year-to-date as well (Ford's cash flow): take the reading that gives more even quarters.
            both = w.copy()
            both[1, fix] -= w[0, fix]
            both[2, fix] -= w[1, fix]
            lines = fix & used
            if (np.ptp(both, axis=0) < np.ptp(out, axis=0))[lines].mean() > 0.5:
                out, what = both, "Q2+Q3 were year-to-date"
        ok = not fix[key] or (normal(out) if income else misfit(out) < misfit(w))
        return (out, what, False) if ok else (None, "", False)
    if not income and a[key] > 0 and adds_up[key] and w[3, key] < 0:
        best = None
        for j in (1, 2):
            x = w.copy()
            x[j] -= w[:j].sum(0)
            x[3, adds_up] += w[:j, adds_up].sum(0)
            keep = ~adds_up & ~tail[j]
            x[:, keep] = w[:, keep]
            if best is None or misfit(x) < misfit(best[0]):
                best = x, f"Q{j + 1} was year-to-date, Q4 made up for it"
        if normal(best[0]):
            return *best, False
    return None, "", False


def _repair(quarters: list[dict], annual: list[dict], key: str, revenue: pd.Series | None = None
            ) -> tuple[list[dict], list[tuple]]:
    """Repaired records, and (fiscal year-end, what was done, quarters replaced outright?, quarter dates) per year."""
    q, a = pd.DataFrame(quarters), pd.DataFrame(annual)
    if q.empty or a.empty:
        return quarters, []
    lines = [c for c in q.columns if c in a and c not in _NOT_FLOWS
             and pd.api.types.is_numeric_dtype(q[c]) and pd.api.types.is_numeric_dtype(a[c])]
    q[lines] = q[lines].astype(float)
    if revenue is None:
        dates = pd.to_datetime(q["date"]).sort_values()
        per_day = q[REV].reindex(dates.index) / dates.diff().dt.days.clip(60, 130).fillna(91)
        usual = per_day.rolling(9, center=True, min_periods=5).median()
    log = []
    for year, idx, days in _years(q, a):
        weight, around = days, None
        if revenue is None:
            around = usual.reindex(idx).to_numpy(float)
            if not (around > 0).all():
                continue
        else:
            weight = revenue.reindex(pd.to_datetime(q.loc[idx, "date"]), method="nearest",
                                     tolerance=pd.Timedelta(days=10)).to_numpy(float)
            if not (weight > 0).all():
                continue
        fixed, what, replaced = _repair_year(q.loc[idx, lines].to_numpy(float), year[lines].to_numpy(float),
                                             lines.index(key), weight, around)
        if fixed is not None:
            q.loc[idx, lines] = fixed
            log.append((year["date"], what, replaced, list(q.loc[idx, "date"])))
    return (q.to_dict("records") if log else quarters), log


def repair_statements(income: list[dict], cash_flow: list[dict], income_annual: list[dict],
                      cash_flow_annual: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Repaired quarterly income and cash flow records, and a log with one
    {statement, period_end, repair} per fiscal year changed."""
    income, i_log = _repair(income, income_annual, REV)
    inc = pd.DataFrame(income)
    revenue = (inc.assign(date=pd.to_datetime(inc["date"])).drop_duplicates("date")
               .set_index("date")[REV].sort_index().astype(float))
    cash_flow, c_log = _repair(cash_flow, cash_flow_annual, DA, revenue)

    # FMP's EBITDA uses the cash flow statement's depreciation, so it inherits a quarter that can't be right.
    redo = {d for _, _, replaced, dates in c_log if replaced for d in dates}
    if redo:
        da = {r["date"]: r[DA] for r in cash_flow if r["date"] in redo}
        income = [{**r, DA: da[r["date"]],
                   "ebitda": r["incomeBeforeTax"] + r["interestExpense"] + da[r["date"]]} if r["date"] in da else r
                  for r in income]
    return income, cash_flow, [{"statement": s, "period_end": end, "repair": what}
                               for s, log in (("income", i_log), ("cash flow", c_log)) for end, what, _, _ in log]


def half_yearly(dates: pd.DatetimeIndex) -> np.ndarray:
    """Which of these (ascending) statement dates are half-year reports."""
    gap = pd.Series(dates).diff().dt.days.between(*HALF_YEAR_DAYS)
    run = gap.groupby((~gap).cumsum()).transform("sum") >= HALF_YEAR_RUN
    half = gap & run
    return (half | (half.shift(-1, fill_value=False) & ~half)).to_numpy() if half.any() else half.to_numpy()


def repair_shares(ticker: str, income: list[dict]) -> tuple[list[dict], list[dict]]:
    """Income records with the diluted share count repaired, and a log like repair_statements'."""
    rows = sorted(income, key=lambda r: r["date"])
    raw = np.array([r[SHARES] or 0 for r in rows], float)
    new = raw.copy()

    # Half-year reports: FMP may have added up the two quarters' share counts. EPS gives it away.
    for i in np.flatnonzero(half_yearly(pd.DatetimeIndex([r["date"] for r in rows]))):
        if rows[i]["netIncome"] and 1.9 < rows[i]["epsDiluted"] * raw[i] / rows[i]["netIncome"] < 2.1:
            new[i] /= 2

    # Splits: from the latest quarter back, the factor that keeps the count closest to the quarter after it.
    factors, level = np.array([1, *SHARE_FACTORS.get(ticker, ())]), None
    for i in range(len(new) - 1, -1, -1):
        if new[i] > 0:
            if level is not None:
                new[i] *= factors[np.abs(np.log(new[i] * factors / level)).argmin()]
            level = new[i]

    # One or two quarters off the level on both sides of them (or missing).
    for n in (1, 2):
        for i in range(1, len(new) - n):
            lo, hi = sorted((new[i - 1], new[i + n]))
            mid = new[i:i + n]
            if lo > 0 and hi / lo < SHARE_LEVEL and ((mid < lo / SHARE_OUTLIER).all() or (mid > hi * SHARE_OUTLIER).all()):
                new[i:i + n] = (lo + hi) / 2

    log = [{"statement": "share count", "period_end": r["date"], "repair": f"{a / 1e6:.1f}M -> {b / 1e6:.1f}M"}
           for r, a, b in zip(rows, raw, new) if a != b]
    if not log:
        return income, log
    fixed = {r["date"]: b for r, b in zip(rows, new)}
    return [{**r, SHARES: fixed[r["date"]]} for r in income], log


# line: (sign it must have, line to use instead if it has that sign)
SIGNED_LINES = {
    "capitalExpenditure": (-1, "investmentsInPropertyPlantAndEquipment"),
    "commonDividendsPaid": (-1, "netDividendsPaid"),
    "stockBasedCompensation": (1, None),
}
SIGN_ALT_MIN = 0.25  # the alternative line is used only if at least this share of the neighbors' average


def repair_signs(cash_flow: list[dict]) -> tuple[list[dict], list[dict]]:
    """Cash flow records with wrong-signed SIGNED_LINES quarters replaced, and a log like repair_statements'."""
    rows = sorted(cash_flow, key=lambda r: r["date"])
    fixed, log = {}, []
    for line, (sign, alternative) in SIGNED_LINES.items():
        values = [r.get(line) or 0 for r in rows]
        for i, v in enumerate(values):
            if v * sign >= 0:
                continue
            around = [values[j] for j in (i - 1, i + 1) if 0 <= j < len(values) and values[j] * sign >= 0]
            average = sum(around) / len(around) if around else 0.0
            alt = rows[i].get(alternative) if alternative else None
            if alt is not None and alt * sign >= 0 and alt != v and abs(alt) >= SIGN_ALT_MIN * abs(average):
                new, how = alt, alternative
            else:
                new, how = average, "average of the quarters around it"
            fixed.setdefault(rows[i]["date"], {})[line] = new
            log.append({"statement": "cash flow", "period_end": rows[i]["date"],
                        "repair": f"{line} {v / 1e6:.1f}M has the wrong sign; {new / 1e6:.1f}M ({how})"})
    if not fixed:
        return cash_flow, log
    return [{**r, **fixed.get(r["date"], {})} for r in cash_flow], log


BS_TOL = 0.1        # assets and liabilities + equity may differ by 10%
BS_OUTLIER = 2      # assets this many times above or below both neighboring quarters ...
BS_LEVEL = 1.3      # ... when those are this close to each other


def _further(value: float, other: float, around: np.ndarray) -> bool:
    """Whether value is further than other from the quarters around it (the median of the
    nonzero ones), i.e. whether total assets rather than the liabilities-and-equity total is wrong.
    True when there is nothing to compare with."""
    around = around[(around > 0) & (around != value)]
    if not len(around):
        return True
    ref = np.median(around)
    return abs(np.log(value / ref)) > abs(np.log(other / ref))


def check_balance_sheets(balance: list[dict]) -> tuple[list[dict], list[dict]]:
    """Balance sheet records without the ones that don't add up, and a log like repair_statements'."""
    rows = sorted(balance, key=lambda r: r["date"])
    assets = np.array([r.get("totalAssets") or 0 for r in rows], float)
    bad = {}
    for i, r in enumerate(rows):
        # Only total assets and stockholders' equity feed the panel. totalLiabilities is often
        # mis-tagged, and the liabilities-and-equity total is sometimes zero or leaves out
        # minority interests, so a mismatch only drops the quarter when the total assets are
        # the odd one out against the neighboring quarters.
        total = r.get("totalLiabilitiesAndTotalEquity") or 0
        if assets[i] <= 0:
            bad[r["date"]] = "total assets are zero"
        elif total > 0 and abs(assets[i] - total) > BS_TOL * max(assets[i], total) and                 _further(assets[i], total, assets[max(i - 1, 0):i + 2]):
            bad[r["date"]] = f"total assets {assets[i] / 1e6:.0f}M, liabilities and equity {total / 1e6:.0f}M"
        elif 0 < i < len(rows) - 1:
            lo, hi = sorted((assets[i - 1], assets[i + 1]))
            if lo > 0 and hi / lo < BS_LEVEL and (assets[i] > BS_OUTLIER * hi or assets[i] < lo / BS_OUTLIER):
                bad[r["date"]] = f"total assets {assets[i] / 1e6:.0f}M between {assets[i - 1] / 1e6:.0f}M and {assets[i + 1] / 1e6:.0f}M"
    log = [{"statement": "balance sheet", "period_end": d, "repair": f"dropped: {why}"} for d, why in bad.items()]
    return [r for r in balance if r["date"] not in bad], log

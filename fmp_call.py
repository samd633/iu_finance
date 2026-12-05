"""
FMP API data-fetching + TTM calendarization layer. Returns raw-derived
DataFrames — no cross-cutting judgment calls beyond calendarization itself.

Metrics are built from quarterly statements as trailing-twelve-month (TTM)
aggregates, one row per calendar period, each snapped to the nearest
calendar target date. With freq="Q" (default) the targets are calendar
quarter-ends (Mar 31, Jun 30, Sep 30, Dec 31); with freq="A" there is one
target per year (default Dec 31). This puts companies with different fiscal
year-ends (AAPL ~Sep, MSFT Jun 30, NVDA ~Jan, ...) on the same economic
period so cross-sectional comparisons are apples-to-apples:

  - Flow fields (income statement, cash flow) are TTM sums of the 4 quarters
    ending at the snapped quarter-end (period averages, e.g. diluted share
    count, are TTM-averaged instead of summed). Quarterly rows are still TTM,
    so ratios like P/E stay annualized and free of seasonality.
  - Stock fields (balance sheet) are the point-in-time snapshot from that
    same quarter-end.
  - When no quarter actually lands on the target date, we snap to the
    nearest reported quarter-end rather than interpolating; the actual date
    used and its offset from the target are reported alongside each row
    (`_actual_period_end`, `_offset_days`) so a large snap (e.g. NVDA vs a
    calendar quarter-end) is visible rather than hidden.
  - Quarters FMP reports wrongly (year-to-date figures in a single quarter,
    share counts not adjusted for a split, wrong-signed capex, dividends or
    stock compensation) are repaired first, and balance sheets that don't add
    up are dropped; see statement_repair. Price histories are repaired too
    (spin-offs FMP treats as splits, bad jumps in adjusted closes); see price_repair.
  - FIELD.N in metrics.JSON always means "N years back", whatever the
    frequency (it shifts 4N rows on quarterly data), so a formula like
    EPS_CAGR_5Yr means the same thing at either frequency.
"""
import re
import time
import threading
import requests
import requests_cache
import numpy as np
import pandas as pd

from metrics_cfg import load_metrics_cfg
from sp_membership import SP500Membership
from price_repair import price_factors, repair_adjusted
from statement_repair import check_balance_sheets, half_yearly, repair_shares, repair_signs, repair_statements

FMP_BASE = "https://financialmodelingprep.com/stable"
requests_cache.install_cache('fmp_cache', expire_after=86400, allowable_codes=(200,))

with open("fmp_key.txt") as f:
    API_KEY = f.read().strip()

METRICS_CFG = load_metrics_cfg()

# APIs that represent a period average/rate rather than a period flow —
# TTM-aggregate with a rolling mean instead of a rolling sum.
_AVERAGE_APIS = {"weightedAverageShsOutDil"}

# Sector/industry for former S&P 500 members whose FMP profile is missing
# (delisted, no profile) or now describes a different company that reused
# the ticker. Values use FMP's own taxonomy so they group with live profiles.
PROFILE_OVERRIDES = {
    "AABA": ("Communication Services", "Internet Content & Information"),   # Yahoo while in the index (left 2017-06)
    "AGN":  ("Healthcare", "Drug Manufacturers - Specialty & Generic"),     # Allergan
    "APC":  ("Energy", "Oil & Gas Exploration & Production"),               # Anadarko; profile is now ARKO Petroleum
    "AVP":  ("Consumer Defensive", "Household & Personal Products"),        # Avon Products
    "BMS":  ("Consumer Cyclical", "Packaging & Containers"),                # Bemis
    "BXLT": ("Healthcare", "Biotechnology"),                                # Baxalta
    "CELG": ("Healthcare", "Biotechnology"),                                # Celgene
    "CXO":  ("Energy", "Oil & Gas Exploration & Production"),               # Concho Resources
    "DNR":  ("Energy", "Oil & Gas Exploration & Production"),               # Denbury
    "DTV":  ("Communication Services", "Telecommunications Services"),      # DirecTV
    "ETFC": ("Financial Services", "Financial - Capital Markets"),          # E*TRADE
    "FLIR": ("Technology", "Hardware, Equipment & Parts"),                  # FLIR Systems (as acquirer Teledyne)
    "FTR":  ("Communication Services", "Telecommunications Services"),      # Frontier Communications
    "JCP":  ("Consumer Cyclical", "Department Stores"),                     # J. C. Penney
    "LM":   ("Financial Services", "Asset Management"),                     # Legg Mason
    "NBL":  ("Energy", "Oil & Gas Exploration & Production"),               # Noble Energy
    "QEP":  ("Energy", "Oil & Gas Exploration & Production"),               # QEP Resources
    "RHT":  ("Technology", "Software - Infrastructure"),                    # Red Hat
    "RTN":  ("Industrials", "Aerospace & Defense"),                         # Raytheon
    "SNI":  ("Communication Services", "Entertainment"),                    # Scripps Networks
    "SPLS": ("Consumer Cyclical", "Specialty Retail"),                      # Staples; profile is now a PIMCO ETF
    "TIF":  ("Consumer Cyclical", "Luxury Goods"),                          # Tiffany
    "TSS":  ("Financial Services", "Financial - Credit Services"),          # Total System Services (as acquirer GPN)
    "TWC":  ("Communication Services", "Telecommunications Services"),      # Time Warner Cable
    "VAR":  ("Healthcare", "Medical - Instruments & Supplies"),             # Varian Medical
    "VIAB": ("Communication Services", "Entertainment"),                    # Viacom
    "WPX":  ("Energy", "Oil & Gas Exploration & Production"),               # WPX Energy
    "XEC":  ("Energy", "Oil & Gas Exploration & Production"),               # Cimarex Energy
}

# Where FMP's daily prices under a ticker belong to another company for part of
# the history, or are kept under another symbol: ticker -> (price symbol, first
# day, last day) to use, None = no limit.
PRICE_OVERRIDES = {
    "AGN":  ("AGN", "2015-06-15", None),   # earlier prices are the old Allergan's; the statements are Actavis's
    "DTV":  ("DTV", None, "2015-07-24"),   # DirecTV until AT&T bought it
    "EP":   ("EP", None, "2000-01-01"),    # El Paso: FMP's EP closes are another company's (about $1.40 in 2012)
    "VIAC": ("PSKY", None, None),          # CBS / ViacomCBS / Paramount: FMP's full price history is under PSKY
}

# Max days between a balance-sheet / cash-flow record and the income-statement
# quarter-end it is matched to (see _get_primitive_fields).
ALIGN_TOLERANCE_DAYS = 10

# A calendar quarter that no reported quarter-end is nearest to reuses the last
# report if it ended at most this many days earlier. Companies with one 16- or
# 17-week fiscal quarter (AutoZone, Costco, Kroger) otherwise lose a quarter every year.
CARRY_FORWARD_DAYS = 65

# An earnings report older than this at the forward-return start is stale
# (about one quarter plus a late-report margin), so surprise fields go NaN.
STALE_REPORT_DAYS = 135

# FMP's analyst grades history starts in February 2012 for every ticker, so
# trailing windows reaching earlier than this would be truncated.
GRADES_START = pd.Timestamp("2012-02-01")

_MONTH_ABBR = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
               "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]

# Shared across instances: building it downloads the full membership history.
_MEMBERSHIP = None
_MEMBERSHIP_LOCK = threading.Lock()

# Benchmark (non-ticker) daily prices, e.g. ^GSPC / SPY, shared across
# instances so a multi-ticker run fetches each benchmark once rather than
# once per ticker. Fetched from a fixed early date to cover any ticker.
_BENCHMARK_START = "1995-01-01"
_BENCHMARK_PRICES: dict[tuple[str, bool], pd.Series] = {}
_BENCHMARK_LOCK = threading.Lock()


def _get_membership() -> SP500Membership:
    global _MEMBERSHIP
    with _MEMBERSHIP_LOCK:
        if _MEMBERSHIP is None:
            _MEMBERSHIP = SP500Membership(API_KEY)
    return _MEMBERSHIP


def _trailing_year(col: pd.Series, mean: bool) -> pd.Series:
    """Sum (or mean) of the last four quarters at every statement date. Half-year
    reports (Coca-Cola Europacific) count as two quarters; NaN where the last
    reports don't make exactly one year."""
    months = np.where(half_yearly(col.index), 6, 3)
    if (months == 3).all():
        window = col.rolling(4, min_periods=4)
        return window.mean() if mean else window.sum()
    out = pd.Series(np.nan, index=col.index)
    for i in range(len(col)):
        n = int(np.searchsorted(np.cumsum(months[i::-1]), 12)) + 1
        if n <= i + 1 and months[i + 1 - n:i + 1].sum() == 12:
            last = col.iloc[i + 1 - n:i + 1]
            out.iloc[i] = last.mean(skipna=False) if mean else last.sum(skipna=False)
    return out


def _get_json(url: str, params: dict):
    """GET with retry/backoff on HTTP 429 (FMP per-minute rate limit)."""
    for attempt in range(6):
        resp = requests.get(url, params=params, timeout=60)
        if resp.status_code != 429:
            break
        time.sleep(min(60, 5 * 2 ** attempt))
    resp.raise_for_status()
    return resp.json()


def _dedupe_statements(records: list[dict]) -> list[dict]:
    """One statement per period-end date.

    FMP occasionally returns the same quarter twice under different fiscal
    labels (e.g. AIV's 2024-12-31 balance sheet as both FY2024 Q4 and FY2025
    Q3, with different values). Keep the record whose (period, fiscal-year
    offset) matches the company's usual label for that calendar month, as
    learned from its non-duplicated quarters; fall back to the latest-accepted.
    """
    df = pd.DataFrame(records)
    if df.empty or not df["date"].duplicated().any():
        return records
    month = pd.to_datetime(df["date"]).dt.month
    label = list(zip(df["period"], df["fiscalYear"].astype(int) - pd.to_datetime(df["date"]).dt.year))
    unique = ~df["date"].duplicated(keep=False)
    usual = (pd.DataFrame({"month": month[unique], "label": [label[i] for i in df.index[unique]]})
             .groupby("month")["label"].agg(lambda s: s.mode().iloc[0]))
    df["_fits"] = [usual.get(m) == lab for m, lab in zip(month, label)]
    df["_accepted"] = df.get("acceptedDate", df.get("filingDate"))
    keep = (df.sort_values(["_fits", "_accepted"])
              .drop_duplicates("date", keep="last").index)
    return [records[i] for i in sorted(keep)]


def _fetch_daily_bars(symbol: str, start: str, adjusted: bool) -> pd.DataFrame:
    """Daily close and volume from `start` through today, fetched in 10-year
    chunks because FMP truncates each response to 5,000 rows (~20 years)."""
    endpoint, close = ("dividend-adjusted", "adjClose") if adjusted else ("full", "close")
    today = pd.Timestamp.today().normalize()
    bars = {}
    chunk_start = pd.Timestamp(start)
    while chunk_start <= today:
        chunk_end = min(chunk_start + pd.DateOffset(years=10, days=-1), today)
        records = _get_json(
            f"{FMP_BASE}/historical-price-eod/{endpoint}",
            {"symbol": symbol, "from": chunk_start.strftime("%Y-%m-%d"),
             "to": chunk_end.strftime("%Y-%m-%d"), "apikey": API_KEY},
        )
        bars.update({pd.Timestamp(r["date"]): (r[close], r.get("volume")) for r in records})
        chunk_start = chunk_end + pd.Timedelta(days=1)
    return pd.DataFrame.from_dict(bars, orient="index", columns=["close", "volume"],
                                  dtype=float).sort_index()


def _fetch_daily_prices(symbol: str, start: str, adjusted: bool) -> pd.Series:
    """Daily closes from `start` through today (see _fetch_daily_bars)."""
    return _fetch_daily_bars(symbol, start, adjusted)["close"]


_FORMULA_FUNCS = {
    # Row-wise (per report date) sample standard deviation across N shifted values,
    # e.g. STDV(EPS.0, EPS.1, EPS.2, EPS.3, EPS.4) for a trailing 5-period standard deviation.
    "STDV": lambda *series: pd.concat(series, axis=1).std(axis=1),
    # Row-wise minimum across N shifted values; NaN if any value is missing.
    "MIN": lambda *series: pd.concat(series, axis=1).min(axis=1, skipna=False),
}


def _eval_formula(formula: str, df: pd.DataFrame, periods_per_year: int = 1) -> pd.Series:
    """Evaluate a metrics.JSON formula against a DataFrame of named field columns.

    FIELD.N syntax shifts the column N *years* backward (e.g. COMM.1 = prior
    year COMM), i.e. N * periods_per_year rows. ROLL_MEAN(FIELD, N) averages
    every period in the trailing N years, current included (20 quarters for
    N=5 on quarterly data); NaN if any period in the window is missing.
    ROLL_MIN / ROLL_MAX(FIELD or expression, N) are the trailing N-year minimum
    / maximum over the same window, with the same missing-data rule.
    `df` must have one row per consecutive period (gaps filled with NaN rows)
    for shifts and windows to be calendar-exact.
    """
    field_names = set(df.columns)
    funcs = {
        **_FORMULA_FUNCS,
        "ROLL_MEAN": lambda s, years: s.rolling(years * periods_per_year,
                                                min_periods=years * periods_per_year).mean(),
        "ROLL_MIN": lambda s, years: s.rolling(years * periods_per_year,
                                               min_periods=years * periods_per_year).min(),
        "ROLL_MAX": lambda s, years: s.rolling(years * periods_per_year,
                                               min_periods=years * periods_per_year).max(),
    }

    def replacer(m):
        name = m.group(1)
        if name not in field_names:
            return m.group(0)
        shift = int(m.group(2)) * periods_per_year if m.group(2) is not None else 0
        if shift == 0:
            return f'__df["{name}"]'
        return f'__df["{name}"].shift({shift})'

    transformed = re.sub(r'\b([A-Za-z_][A-Za-z0-9_]*)(?:\.(\d+))?', replacer, formula)
    return eval(transformed, {"__df": df, **funcs})


class FMP_Financial:
    def __init__(self,
                 ticker: str,
                 n: int = 40,
                 freq: str = "Q",
                 month: int = 12,
                 day: int = 31,
                 max_offset_days: int = 45):
        """
        n: number of calendarized (TTM) periods to return — quarters when
            freq="Q" (default 40 = 10 years), years when freq="A".
        freq: "Q" for one row per calendar quarter-end, "A" for one row per
            year at the month/day target.
        month, day: annual target date (freq="A" only, default Dec 31), so
            different tickers can be compared on the same reporting date
            regardless of fiscal year-end.
        max_offset_days: a reported quarter-end is dropped if it is more than
            this many days from its nearest target date (default 45, half a
            quarter) — on annual data this keeps off-cycle quarters (and a
            not-yet-reported current year) from masquerading as a year-end.
        """
        if freq not in ("Q", "A"):
            raise ValueError(f"freq must be 'Q' or 'A', got {freq!r}")
        self.ticker = ticker.upper()
        self.period = "quarter"  # all fetches are quarterly; output rows are TTM, calendarized
        self.n = n
        self.freq = freq
        self.month = month
        self.day = day
        self.max_offset_days = max_offset_days
        self._periods_per_year = 4 if freq == "Q" else 1
        self._period_freq = "Q-DEC" if freq == "Q" else f"A-{_MONTH_ABBR[month - 1]}"
        # Quarters of raw history to pull: n requested periods + 5 years for
        # deep-shift metrics (5Yr CAGR/variance) + 1 year for the AVG_*
        # field's own prior-year shift + 2 years slack for the TTM rolling
        # window and quarter-end snapping at the earliest selected point.
        self._n_quarters = n * (4 // self._periods_per_year) + 8 * 4
        self._income_stmt   = None
        self._balance_sheet = None
        self._cash_flow     = None
        self.statement_repairs = []  # what statement_repair changed
        self._profile       = None
        self._daily_prices  = {}
        self._prices        = {}
        self._offset_prices = {}
        self._earnings      = None
        self._grades        = None

    def _fetch(self, endpoint: str, **extra_params) -> list[dict]:
        records = _get_json(
            f"{FMP_BASE}/{endpoint}",
            {"symbol": self.ticker, "period": self.period,
             "apikey": API_KEY, **extra_params},
        )
        if not records:
            raise ValueError(f"FMP returned no {endpoint} data for {self.ticker}")
        return _dedupe_statements(records)

    def _load_flow_statements(self) -> None:
        """Quarterly income and cash flow statements, checked against the annual ones."""
        endpoints = ("income-statement", "cash-flow-statement")
        quarterly = [self._fetch(e, limit=self._n_quarters) for e in endpoints]
        annual = [_dedupe_statements(_get_json(f"{FMP_BASE}/{e}", {
            "symbol": self.ticker, "period": "annual", "limit": self._n_quarters // 4 + 2, "apikey": API_KEY}))
            for e in endpoints]
        income, self._cash_flow, log = repair_statements(*quarterly, *annual)
        self._income_stmt, share_log = repair_shares(self.ticker, income)
        self._cash_flow, sign_log = repair_signs(self._cash_flow)
        self.statement_repairs += log + share_log + sign_log

    def _get_income_stmt(self) -> list[dict]:
        if self._income_stmt is None:
            self._load_flow_statements()
        return self._income_stmt

    def _get_balance_sheet(self) -> list[dict]:
        if self._balance_sheet is None:
            # One extra year of quarters so prior-year shift formulas (e.g. AVG_COMM)
            # cover every calendarized date we might select.
            balance = self._fetch("balance-sheet-statement", limit=self._n_quarters + 4)
            self._balance_sheet, log = check_balance_sheets(balance)
            self.statement_repairs += log
        return self._balance_sheet

    def _get_cash_flow(self) -> list[dict]:
        if self._cash_flow is None:
            self._load_flow_statements()
        return self._cash_flow

    def _get_profile(self) -> dict:
        """FMP company profile (sector, industry, ...). Current classification
        only — FMP keeps no history, so it applies to every period."""
        if self._profile is None:
            records = _get_json(f"{FMP_BASE}/profile",
                                {"symbol": self.ticker, "apikey": API_KEY})
            self._profile = dict(records[0]) if records else {}
            if self.ticker in PROFILE_OVERRIDES:
                sector, industry = PROFILE_OVERRIDES[self.ticker]
                self._profile.update(sector=sector, industry=industry)
        return self._profile

    def _get_earnings(self) -> pd.DataFrame:
        """Reported quarters from FMP's earnings endpoint: announcement date,
        actual and consensus-estimate EPS and revenue (estimates as recorded
        just before each report). Empty frame if FMP has none for the ticker."""
        if self._earnings is None:
            try:
                records = _get_json(f"{FMP_BASE}/earnings",
                                    {"symbol": self.ticker, "limit": 1000, "apikey": API_KEY})
            except requests.HTTPError:
                records = []
            cols = ["epsActual", "epsEstimated", "revenueActual", "revenueEstimated"]
            df = pd.DataFrame(records, columns=["date"] + cols)
            df["date"] = pd.to_datetime(df["date"])
            df[cols] = df[cols].apply(pd.to_numeric, errors="coerce")
            self._earnings = (df[df["epsActual"].notna() | df["revenueActual"].notna()]
                              .drop_duplicates("date").sort_values("date").reset_index(drop=True))
        return self._earnings

    def _get_grades(self) -> pd.DataFrame:
        """Analyst rating actions (date, firm, upgrade/downgrade/maintain) from
        FMP's grades endpoint. Empty frame if FMP has none for the ticker."""
        if self._grades is None:
            try:
                records = _get_json(f"{FMP_BASE}/grades",
                                    {"symbol": self.ticker, "limit": 10000, "apikey": API_KEY})
            except requests.HTTPError:
                records = []
            df = pd.DataFrame(records, columns=["date", "gradingCompany", "action"])
            df["date"] = pd.to_datetime(df["date"])
            self._grades = df.sort_values("date").reset_index(drop=True)
        return self._grades

    def _get_earnings_surprise(self, periods: pd.PeriodIndex, api: str, reports_back: int,
                               quarters: int = 1) -> pd.Series:
        """Surprise of a past earnings report, as known at each period's
        forward-return start (the calendar quarter-end `quarters` after the
        period, the same date as Price). Uses the `reports_back`-th report
        before the latest one announced on or before that date (0 = latest).

        api: "EPS_SURPRISE" = actual - estimate EPS (per share); NaN when
            actual/estimate is beyond 3x either way with |estimate| > 0.01,
            which flags reports where FMP mixed GAAP and adjusted EPS or split
            bases rather than real surprises.
            "REV_SURPRISE_PCT" = (actual - estimate) / estimate revenue x 100;
            NaN if the estimate is <= 0 or actual/estimate is beyond 2x.
            Not used in metrics.JSON: FMP's revenue estimates before ~2021 are
            unreliable (median Tech "beat" 5-10%, vs ~1% from 2022).
        NaN if the latest report is more than STALE_REPORT_DAYS old (the
        company stopped reporting or FMP has a gap)."""
        e = self._get_earnings()
        if api == "EPS_SURPRISE":
            act, est = e["epsActual"], e["epsEstimated"]
            ratio = act / est.where(est.abs() > 0.01)
            value = (act - est).where(~((ratio > 3) | (ratio < 1 / 3)))
        elif api == "REV_SURPRISE_PCT":
            act, est = e["revenueActual"], e["revenueEstimated"]
            ratio = act / est.where(est > 0)
            value = ((act - est) / est * 100).where(ratio.between(0.5, 2))
        else:
            raise ValueError(f"Unknown earnings API {api!r}")
        result = {}
        for p in periods:
            asof = self._quarter_end(p, quarters)
            known = e.index[e["date"] <= asof]
            ok = (len(known) > reports_back
                  and (asof - e.loc[known[-1], "date"]).days <= STALE_REPORT_DAYS)
            result[p] = value.loc[known[-1 - reports_back]] if ok else None
        return pd.Series(result, dtype=float).reindex(periods)

    def _get_net_upgrades(self, periods: pd.PeriodIndex, months: int, quarters: int = 1) -> pd.Series:
        """(Upgrades - downgrades) over the `months` before each period's
        forward-return start, divided by the number of distinct firms that
        issued any rating action on the stock in the 12 months before it (a
        coverage count, so heavily covered stocks don't dominate). NaN when no
        firm acted in those 12 months (no usable coverage), and before FMP's
        grades history covers the full 12 months (GRADES_START)."""
        g = self._get_grades()
        result = {}
        for p in periods:
            asof = self._quarter_end(p, quarters)
            if asof - pd.DateOffset(months=12) < GRADES_START:
                result[p] = None
                continue
            year = g[(g["date"] <= asof) & (g["date"] > asof - pd.DateOffset(months=12))]
            coverage = year["gradingCompany"].nunique()
            win = year[year["date"] > asof - pd.DateOffset(months=months)]
            net = (win["action"] == "upgrade").sum() - (win["action"] == "downgrade").sum()
            result[p] = net / coverage if coverage else None
        return pd.Series(result, dtype=float).reindex(periods)

    def _get_filings(self) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        """(period-end date, SEC filing date) pairs, one per quarterly income-statement period."""
        return sorted(
            (pd.Timestamp(item["date"]), pd.Timestamp(item["filingDate"]))
            for item in self._get_income_stmt()
        )

    def _get_daily_prices(self, symbol: str | None = None, adjusted: bool = False) -> pd.Series:
        """Daily close prices (of `symbol`, default this ticker) spanning from
        12 months before the earliest filing date through today, so forward
        (lookahead) prices are available wherever the market has caught up.
        The earliest filings' 24-month lookbacks fall outside this range and
        come back empty; the returned periods are recent enough that they are
        covered.

        adjusted=True uses dividend-adjusted closes (splits and dividends), so
        ratios of these prices are total returns rather than price returns.
        """
        symbol = symbol or self.ticker
        key = (symbol, adjusted)
        if symbol != self.ticker:
            with _BENCHMARK_LOCK:
                if key not in _BENCHMARK_PRICES:
                    _BENCHMARK_PRICES[key] = _fetch_daily_prices(symbol, _BENCHMARK_START, adjusted)
            return _BENCHMARK_PRICES[key]
        return self._get_daily_bars(adjusted)["close"]

    def _get_daily_bars(self, adjusted: bool = False) -> pd.DataFrame:
        """This ticker's daily close and volume over the _get_daily_prices range,
        repaired (spin-offs FMP treats as splits, bad adjusted-close jumps; see price_repair)."""
        if not self._daily_prices:
            # Earliest filing date, not the first quarter's: FMP sometimes gives an
            # old quarter a filing date decades late (Philip Morris's 2001Q3: 2022).
            first_filing = min(filed for _, filed in self._get_filings())
            start = (first_filing - pd.DateOffset(months=12, days=10)).strftime("%Y-%m-%d")
            symbol, first, last = PRICE_OVERRIDES.get(self.ticker, (self.ticker, None, None))
            full = _fetch_daily_bars(symbol, start, False).loc[first:last]
            adj = _fetch_daily_bars(symbol, start, True).loc[first:last]
            splits = _get_json(f"{FMP_BASE}/splits", {"symbol": symbol, "apikey": API_KEY})
            factors, log = price_factors(self.ticker, full["close"], splits)
            adj_close, adj_log = repair_adjusted(self.ticker, adj["close"], full["close"])
            self._daily_prices = {False: full.assign(close=full["close"] * factors),
                                  True: adj.assign(close=adj_close)}
            self.statement_repairs += log + adj_log
        return self._daily_prices[adjusted]

    def _get_dollar_volume(self) -> pd.Series:
        """Daily traded value (close x volume, both split-adjusted, no
        dividend adjustment), e.g. to pick the most liquid share class."""
        bars = self._get_daily_bars(adjusted=False)
        return bars["close"] * bars["volume"]

    def _get_prices(self, symbol: str | None = None, adjusted: bool = False) -> pd.Series:
        """Average close price over the 3 trading days on/after each period's SEC
        filing date (not the fiscal period-end date), indexed by period-end date.

        The filing date is when financials actually become public, so pricing off
        it avoids look-ahead bias; averaging a few days past it smooths the
        immediate earnings-reaction jump rather than pricing off a single day.
        An index `symbol` (e.g. ^GSPC) is priced the same way off this ticker's
        filing dates.
        """
        key = (symbol, adjusted)
        if key not in self._prices:
            daily = self._get_daily_prices(symbol, adjusted)
            prices = {}
            for period_end, filing_date in self._get_filings():
                window = daily[daily.index >= filing_date].iloc[:3]
                # Same guard as the offset prices: no price if the stock wasn't trading yet.
                ok = len(window) > 0 and (window.index[0] - filing_date).days <= 7
                prices[period_end] = window.mean() if ok else None
            self._prices[key] = pd.Series(prices, dtype=float).sort_index()
        return self._prices[key]

    def _get_offset_prices(self, months: int, symbol: str | None = None,
                           adjusted: bool = False) -> pd.Series:
        """Average close over the 3 trading days on/after the date `months`
        calendar months from each period's filing date (negative = lookback,
        positive = lookahead), indexed by period-end date. This is the same
        3-day averaging (and filing-date anchor) as the Price field, so start
        and end prices of a return are measured the same way. Passing an index
        `symbol` (e.g. ^GSPC) uses this ticker's own filing dates, so the
        benchmark is priced on exactly the same dates.
        """
        key = (months, symbol, adjusted)
        if key not in self._offset_prices:
            daily = self._get_daily_prices(symbol, adjusted)
            result = {}
            for period_end, filing_date in self._get_filings():
                target = filing_date + pd.DateOffset(months=months)
                window = daily[daily.index >= target].iloc[:3]
                # Require 3 real trading days starting at the target date (a
                # week covers weekends/holidays): pre-listing lookbacks don't
                # pick up IPO-day prices, and lookaheads the market hasn't
                # reached yet (or past a delisting) stay NaN.
                ok = len(window) == 3 and (window.index[0] - target).days <= 7
                result[period_end] = window.mean() if ok else None
            self._offset_prices[key] = pd.Series(result, dtype=float).sort_index()
        return self._offset_prices[key]

    def _get_membership(self) -> pd.Series:
        """'Y'/'N' S&P 500 membership on each period's SEC filing date (when the
        report became public — the same anchor as Price), indexed by period-end date.
        """
        membership = _get_membership()
        return pd.Series({
            period_end: "Y" if membership.is_member(self.ticker, filing_date) else "N"
            for period_end, filing_date in self._get_filings()
        }).sort_index()

    def _quarter_end(self, period: pd.Period, quarters: int) -> pd.Timestamp:
        """Calendar quarter-end `quarters` quarters after `period` (quarterly panels only)."""
        if self.freq != "Q":
            raise ValueError("Quarter-end fields need freq='Q'")
        return (period + quarters).end_time.normalize()

    def _get_quarter_end_prices(self, periods: pd.PeriodIndex, quarters: int,
                                symbol: str | None = None, adjusted: bool = False,
                                months_back: int = 0, after_delisting: str | None = None) -> pd.Series:
        """Close on the last trading day on or before the calendar quarter-end
        `quarters` quarters after each period (or the month-end `months_back`
        months before it), indexed by period. Every company is priced on the
        same dates, so forward returns built from these share one window per
        period. NaN if that day is more than 7 days before the target date (not
        yet listed, stopped trading, or the date is still in the future).
        Non-positive closes are dropped as bad data (FMP's adjusted series for
        RAI is 0 before 2015, which made its forward returns infinite).

        after_delisting: a benchmark symbol (e.g. "SPY"). For a company whose prices
        end before the target date (acquired or delisted), the last close grown by
        the benchmark's return from that day to the target, i.e. the proceeds
        reinvested in the benchmark. Forward returns then count takeovers instead of
        dropping them; the start price (QE1) never uses this, so a company gone by
        the start still has no return."""
        daily = self._get_daily_prices(symbol, adjusted).dropna()
        daily = daily[daily > 0]
        bench = None
        if after_delisting and len(daily):
            bench = self._get_daily_prices(after_delisting, adjusted).dropna()
            bench = bench[bench > 0]
        result = {}
        for p in periods:
            target = self._quarter_end(p, quarters) - pd.offsets.MonthEnd(months_back)
            before = daily[daily.index <= target]
            ok = len(before) > 0 and (target - before.index[-1]).days <= 7
            result[p] = before.iloc[-1] if ok else None
            if not ok and bench is not None and len(before) and before.index[-1] == daily.index[-1]:
                # Stopped trading for good before the target (not a gap in the prices),
                # and the target has passed.
                last = daily.index[-1]
                end = bench[bench.index <= target]
                start = bench[bench.index <= last]
                if len(end) and len(start) and (target - end.index[-1]).days <= 7:
                    result[p] = daily.iloc[-1] * end.iloc[-1] / start.iloc[-1]
        return pd.Series(result, dtype=float).reindex(periods)

    def _get_quarter_end_membership(self, periods: pd.PeriodIndex, quarters: int) -> pd.Series:
        """'Y'/'N' S&P 500 membership on the calendar quarter-end `quarters`
        quarters after each period, indexed by period."""
        membership = _get_membership()
        return pd.Series(["Y" if membership.is_member(self.ticker, self._quarter_end(p, quarters)) else "N"
                          for p in periods], index=periods)

    def _get_filed_by(self, dates: pd.Series, quarters: int) -> pd.Series:
        """1 if each period's report (actual period-end `dates`) was filed on or
        before the calendar quarter-end `quarters` quarters after the period,
        0 if filed later, NaN for periods with no report."""
        filed = dict(self._get_filings())
        return pd.Series([float(filed[d] <= self._quarter_end(p, quarters)) if pd.notna(d) and d in filed else None
                          for p, d in dates.items()], index=dates.index, dtype=float)

    def _target_date(self, period: pd.Period) -> pd.Timestamp:
        if self.freq == "Q":
            return period.end_time.normalize()
        return pd.Timestamp(year=period.end_time.year, month=self.month, day=self.day)

    def _assign_periods(self, available: pd.DatetimeIndex) -> pd.DataFrame:
        """Map each reported quarter-end to its nearest calendar target period.

        Returns one row per consecutive period from the first to the last one
        with data (index: PeriodIndex), columns `date` (the actual quarter-end,
        NaT where no quarter landed within max_offset_days) and `offset_days`.
        If two quarter-ends land on the same period, the closer one wins. On
        quarterly data a period left empty reuses the previous report if it is
        at most CARRY_FORWARD_DAYS old (both dates then repeat in two rows).
        """
        rows = []
        for d in available.sort_values():
            p0 = pd.Period(d, freq=self._period_freq)
            p = min((p0 - 1, p0, p0 + 1), key=lambda p: abs((d - self._target_date(p)).days))
            offset = (d - self._target_date(p)).days
            if abs(offset) <= self.max_offset_days:
                rows.append((p, d, offset))
        assigned = pd.DataFrame(rows, columns=["period", "date", "offset_days"])
        assigned = (assigned.loc[assigned["offset_days"].abs()
                                 .groupby(assigned["period"]).idxmin()]
                    .set_index("period"))
        full = pd.period_range(assigned.index.min(), assigned.index.max(),
                               freq=self._period_freq)
        assigned = assigned.reindex(full)
        if self.freq == "Q":
            ends = pd.Series(available, index=available).sort_index()
            for p in assigned.index[assigned["date"].isna()]:
                target = self._target_date(p)
                before = ends[ends.index <= target]
                if len(before) and (target - before.iloc[-1]).days <= CARRY_FORWARD_DAYS:
                    assigned.loc[p, "date"] = before.iloc[-1]
                    assigned.loc[p, "offset_days"] = (before.iloc[-1] - target).days
        return assigned

    def _get_primitive_fields(self) -> pd.DataFrame:
        """BS/IS/CF-sourced fields only, at quarterly frequency: flow fields
        are TTM (trailing-4-quarter) aggregates, stock fields are snapshots.
        Formula/Price/PriceLookback/PriceLookahead/Membership/Profile fields are deferred to the
        calendarized frequency, where FIELD.N shifts mean "N calendar years back".
        """
        fields_cfg = METRICS_CFG["Fields"]

        bs_raw = pd.DataFrame(self._get_balance_sheet())
        is_raw = pd.DataFrame(self._get_income_stmt())
        cf_raw = pd.DataFrame(self._get_cash_flow())
        for raw in (bs_raw, is_raw, cf_raw):
            raw["date"] = pd.to_datetime(raw["date"])

        bs = bs_raw.set_index("date").sort_index()
        is_ = is_raw.set_index("date").sort_index()
        cf = cf_raw.set_index("date").sort_index()
        flow_map = {"IS": is_, "CF": cf}

        # Rows are income-statement quarter-ends (what filing dates and prices
        # key on), plus any earlier balance-sheet-only quarters (the extra
        # year fetched for prior-year averages). BS/CF records are matched to
        # the nearest row within ALIGN_TOLERANCE_DAYS: FMP sometimes dates
        # the statements of one quarter a few days apart (52/53-week fiscal
        # calendars), and a record further off than that is left unmatched
        # rather than blanking the whole row.
        base = is_.index.union(bs.index[bs.index < is_.index.min()])
        tolerance = pd.Timedelta(days=ALIGN_TOLERANCE_DAYS)

        def align(col: pd.Series) -> pd.Series:
            return col.reindex(base, method="nearest", tolerance=tolerance)

        result = pd.DataFrame(index=base)
        for field_name, field_cfg in fields_cfg.items():
            source = field_cfg["Source"]
            if source == "BS":
                col = align(bs[field_cfg["API"]])
            elif source in flow_map:
                api = field_cfg["API"]
                raw_col = flow_map[source][api]
                if field_cfg.get("Aggregation") == "Quarter":
                    agg = raw_col  # single-quarter value, no TTM aggregation
                else:
                    agg = _trailing_year(raw_col, mean=api in _AVERAGE_APIS)
                col = align(agg)
            else:
                continue  # Formula / Price / PriceLookback / PriceLookahead / Membership / Profile — handled in _get_fields

            result[field_name] = col
            formula = field_cfg.get("Formula")
            if formula and formula != "None":
                # Partial expression (e.g. "/ 1_000_000") — prepend field name to form a full expr.
                result[field_name] = _eval_formula(f"{field_name} {formula}", result)
            rounding = field_cfg.get("Rounding")
            if rounding and rounding != "None":
                result[field_name] = result[field_name].round(int(rounding))

        return result

    def _get_fields(self) -> pd.DataFrame:
        fields_cfg = METRICS_CFG["Fields"]
        primitives = self._get_primitive_fields()

        # Every consecutive calendar period from the first to the last with
        # data; periods no quarter-end snapped to stay as all-NaN rows so
        # FIELD.N shifts stay calendar-exact, and are dropped at the end.
        assigned = self._assign_periods(primitives.index)
        periods = assigned.index
        dates = assigned["date"]

        frame = primitives.reindex(dates.values)
        frame.index = periods
        frame["_actual_period_end"] = dates
        frame["_offset_days"] = assigned["offset_days"]

        # Price / PriceLookback / PriceLookahead / Membership / Profile fields, resolved
        # at the snapped dates. API is the offset in months for the latter two.
        for field_name, field_cfg in fields_cfg.items():
            source = field_cfg["Source"]
            symbol = field_cfg.get("Symbol")
            adjusted = field_cfg.get("Adjusted") == "True"
            if source == "Price":
                s = self._get_prices(symbol, adjusted)
            elif source == "PriceLookback":
                s = self._get_offset_prices(-int(field_cfg["API"]), symbol, adjusted)
            elif source == "PriceLookahead":
                s = self._get_offset_prices(int(field_cfg["API"]), symbol, adjusted)
            elif source == "QuarterEndPrice":
                frame[field_name] = self._get_quarter_end_prices(periods, int(field_cfg["API"]), symbol, adjusted,
                                                                 int(field_cfg.get("MonthsBack", 0)),
                                                                 field_cfg.get("AfterDelisting"))
                continue
            elif source == "QuarterEndMembership":
                frame[field_name] = self._get_quarter_end_membership(periods, int(field_cfg["API"]))
                continue
            elif source == "EarningsSurprise":
                frame[field_name] = self._get_earnings_surprise(periods, field_cfg["API"],
                                                                int(field_cfg.get("ReportsBack", 0)))
                continue
            elif source == "AnalystGrades":
                frame[field_name] = self._get_net_upgrades(periods, int(field_cfg["API"]))
                continue
            elif source == "FiledBy":
                frame[field_name] = self._get_filed_by(dates, int(field_cfg["API"]))
                continue
            elif source == "Membership":
                s = self._get_membership()
            elif source == "Profile":
                # Static company attribute (API = profile key), same in every row.
                frame[field_name] = self._get_profile().get(field_cfg["API"])
                continue
            else:
                continue
            s = s.reindex(dates.values)
            s.index = periods
            frame[field_name] = s
            rounding = field_cfg.get("Rounding")
            if rounding and rounding != "None":
                frame[field_name] = frame[field_name].round(int(rounding))

        # Formula fields, in metrics.JSON declaration order so dependencies
        # (e.g. ROE needs AVG_COMM needs COMM) resolve correctly.
        for field_name, field_cfg in fields_cfg.items():
            if field_cfg["Source"] != "Formula":
                continue
            frame[field_name] = _eval_formula(field_cfg["Formula"], frame, self._periods_per_year)
            rounding = field_cfg.get("Rounding")
            if rounding and rounding != "None":
                frame[field_name] = frame[field_name].round(int(rounding))

        return frame

    def _get_metrics(self) -> pd.DataFrame:
        fields = self._get_fields()
        cols = {}  # built up and framed once: inserting column by column fragments the frame

        for subset in METRICS_CFG["Metrics"].values():
            for metric_name, metric_cfg in subset.items():
                rounding = metric_cfg.get("Rounding")
                cols[metric_name] = _eval_formula(metric_cfg["Formula"], fields, self._periods_per_year)
                if rounding and rounding != "None":
                    cols[metric_name] = cols[metric_name].round(int(rounding))
                # "Bottom_If" uses the same field syntax as "Formula" (FIELD.N
                # lags included). Its flag "<metric>.B" is 1 where the condition
                # holds and 0 where it doesn't or can't be evaluated (missing
                # data), so PanelPrep fills only the flagged missing ranks with
                # the bottom bucket and every other missing rank with the middle.
                if "Bottom_If" in metric_cfg:
                    flag = _eval_formula(metric_cfg["Bottom_If"], fields, self._periods_per_year)
                    cols[f"{metric_name}.B"] = flag.fillna(False).astype(bool).astype(int)

        # Column suffixes for backtesting: ".Y" = target (set in metrics.JSON),
        # ".D" = drop (neither predictor nor target, e.g. filters/metadata),
        # ".B" = Bottom_If flag of the metric it suffixes;
        # unsuffixed columns are predictors.
        cols["_actual_period_end.D"] = fields["_actual_period_end"]
        cols["_offset_days.D"] = fields["_offset_days"]
        result = pd.DataFrame(cols, index=fields.index)
        # Drop calendar periods no reported quarter-end snapped to.
        result = result[result["_actual_period_end.D"].notna()]
        return result.iloc[-self.n:]


if __name__ == "__main__":
    FMP_Financial("AAPL")._get_metrics().to_csv("aapl_metrics.csv", index_label="Period")

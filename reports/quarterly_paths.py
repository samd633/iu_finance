"""
Quarter-end values of the backtest portfolios (backtest.py), for the quarterly and
calendar-year views of the backtest (workbook tabs "G4) Annual returns" and
"G5) Quarterly Returns").

The portfolios are backtest.py's own: each 31 March the companies are ranked on their
Q4 data and the top and bottom 20% bought at equal weight, then held without trading
for a year, so their weights drift with prices. Each portfolio is valued at every
quarter-end in between, from daily dividend-adjusted closes. A company that stops
trading is held to its last close and the proceeds earn SPY's return from then on.
Series:
  - Top 20% and Bottom 20% of each candidate model in models.JSON.
  - Sector (equal weight) and Sector (cap weight): every company in the year's
    universe. Cap weight uses market cap on the Q4 data date (31 December), the
    weights backtest.py uses. Neither depends on the model.
  - S&P 500: SPY.

Prices are the panel's: PRICE_OVERRIDES symbols and repaired dividend-adjusted closes
(price_repair), so each 31 March value matches backtest_annual.csv, which takes its
returns from the panel. Companies the backtest valued from prices because they stopped
trading use backtest.py's own prices, as it does. quarterly_check.csv compares each
holding year's return here with backtest_annual.csv. Small gaps (well under a point)
come from those repairs. All prices come from sp_return_history.csv when it exists
(return_history.py; no FMP key needed), else from FMP.

Run from the project root (after backtest.py has the same models):
    python reports/quarterly_paths.py
Writes reports/<sector>_quarterly_<last start year>/ for every sector in models.JSON
(or only REPORT_SECTOR when it is set):
  quarterly_values.csv   growth of 100 from the first 31 March, at each quarter-end
  quarterly_returns.csv  the return in each quarter
  calendar_returns.csv   31 December to 31 December returns for every full calendar
                         year inside the backtest, and their CAGR
  quarterly_check.csv    each holding year's return vs backtest_annual.csv (points)
Columns: model (letter, or "all" for the sector and S&P 500 series), pick (#1 or #2
from model_choices.JSON, blank otherwise) and series.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import backtest as bt  # noqa: E402
import return_history  # noqa: E402
from common import report_sectors, slug  # noqa: E402
from models_cfg import load_models  # noqa: E402
from price_repair import repair_adjusted  # noqa: E402

_repaired: dict[str, pd.Series] = {}


def _daily_repaired(ticker: str) -> pd.Series:
    """Dividend-adjusted closes as the panel uses them: PRICE_OVERRIDES symbol and repair_adjusted.
    From sp_return_history.csv when it exists, else from FMP."""
    if ticker not in _repaired:
        if return_history.available():
            _repaired[ticker] = return_history.closes(ticker, "Repaired_Adj_Close")
            return _repaired[ticker]
        from fmp_call import PRICE_OVERRIDES, _fetch_daily_bars  # needs fmp_key.txt
        try:
            sym, first, last = PRICE_OVERRIDES.get(ticker, (ticker, None, None))
            full = _fetch_daily_bars(sym, "2011-01-01", False)["close"].loc[first:last]
            adj = _fetch_daily_bars(sym, "2011-01-01", True)["close"].loc[first:last]
            _repaired[ticker] = repair_adjusted(ticker, adj, full)[0].dropna()
        except Exception:  # no price history at FMP for this ticker
            _repaired[ticker] = pd.Series(dtype=float)
    return _repaired[ticker]


def growth(ticker: str, start: pd.Timestamp, date: pd.Timestamp, resolved: bool) -> float | None:
    """Value on date of 1 invested in ticker on start (None if it has no price on start).
    resolved: the backtest valued this holding from its own prices (it stopped trading)."""
    px = bt._daily(ticker) if resolved else _daily_repaired(ticker)
    p0 = bt.close_on(px, start)
    if p0 is None:
        return None
    p = bt.close_on(px, date)
    if p is not None:
        return p / p0
    held = px[(px.index > start) & (px.index <= date)]
    if not len(held):
        return None
    spy = bt._daily("SPY")  # stopped trading: last close, then SPY
    return held.iloc[-1] / p0 * bt.close_on(spy, date) / bt.close_on(spy, held.index[-1])


def basket(tickers, weights, start, date, resolved, warn) -> float:
    """Value on date of 1 invested on start in tickers at the given weights, held without trading."""
    g = [growth(t, start, date, (t, start) in resolved) for t in tickers]
    if any(x is None for x in g):
        warn(f"no price for {[t for t, x in zip(tickers, g) if x is None]} on {date:%Y-%m-%d}; left out")
    w = np.array([wt if x is not None and pd.notna(wt) else 0.0 for x, wt in zip(g, weights)])
    return float(np.dot(w, [x if x is not None else 0.0 for x in g]) / w.sum())


def sector_paths(sector, d5, annual, warn):
    """Quarter-end values of the model-independent series, and the (ticker, start) pairs
    the backtest valued from prices."""
    resolved, values, checks = set(), {}, []
    level = {"sector_ew": 1.0, "sector_cw": 1.0, "sp500": 1.0}
    first = pd.Timestamp(annual["start"].iloc[0])
    for k in level:
        values[k] = [(first, 100.0)]
    for _, yr in annual.iterrows():
        start, end = pd.Timestamp(yr["start"]), pd.Timestamp(yr["end"])
        u = d5.xs(pd.Period(start, "Q") - 1, level="Period")
        ret = u[bt.RETURN]
        # The year's universe, as run_sector builds it: a panel return, or valued from prices.
        keep = [t for t in u.index if pd.notna(ret[t]) or bt.resolve_missing(t, start, end)[1] is not None]
        resolved.update((t, start) for t in keep if pd.isna(ret[t]))
        cap = u["Mkt_Cap.D"].where(u["Mkt_Cap.D"] > 0)
        qends = [(pd.Period(start, "Q") + i).end_time.normalize() for i in (1, 2, 3, 4)]
        spy0 = bt.close_on(bt._daily("SPY"), start)
        for k in level:
            for d in qends:
                if k == "sp500":
                    v = bt.close_on(bt._daily("SPY"), d) / spy0
                else:
                    w = [1.0] * len(keep) if k == "sector_ew" else [cap[t] for t in keep]
                    v = basket(keep, w, start, d, resolved, warn)
                values[k].append((d, level[k] * v * 100))
            level[k] *= v
            checks.append({"model": "all", "series": bt.SERIES[k], "start": start.date(),
                           "path_return": (v - 1) * 100, "backtest_return": yr[k]})
    return values, resolved, checks


def model_paths(annual, holdings, resolved, warn):
    values, checks = {}, []
    level = {"top": 1.0, "bottom": 1.0}
    first = pd.Timestamp(annual["start"].iloc[0])
    for k in level:
        values[k] = [(first, 100.0)]
    for _, yr in annual.iterrows():
        start = pd.Timestamp(yr["start"])
        h = holdings[holdings["start"] == start.date()]
        qends = [(pd.Period(start, "Q") + i).end_time.normalize() for i in (1, 2, 3, 4)]
        for k in level:
            tickers = list(h.loc[h["side"] == bt.SERIES[k], "ticker"])
            for d in qends:
                v = basket(tickers, [1.0] * len(tickers), start, d, resolved, warn)
                values[k].append((d, level[k] * v * 100))
            level[k] *= v
            checks.append({"series": bt.SERIES[k], "start": start.date(),
                           "path_return": (v - 1) * 100, "backtest_return": yr[k]})
    return values, checks


def tables(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quarterly returns, and calendar-year (31 Dec to 31 Dec) returns with their CAGR."""
    rets, cal = [], []
    for key, g in rows.groupby(["model", "pick", "series"], sort=False):
        g = g.sort_values("date").set_index("date")["value"]
        q = g.pct_change().dropna()
        rets += [dict(zip(("model", "pick", "series"), key), quarter=str(pd.Period(d, "Q")), quarter_end=d.date(),
                      ret=r * 100) for d, r in q.items()]
        dec = g[g.index.month == 12]
        years = {d.year: v / p - 1 for (d, v), p in zip(dec.iloc[1:].items(), dec.iloc[:-1])}
        row = dict(zip(("model", "pick", "series"), key), **{str(y): r * 100 for y, r in years.items()})
        row[f"cagr_dec{dec.index[0].year}_dec{dec.index[-1].year}"] = \
            ((dec.iloc[-1] / dec.iloc[0]) ** (1 / len(years)) - 1) * 100
        cal.append(row)
    return pd.DataFrame(rets), pd.DataFrame(cal)


def main() -> None:
    all_models = load_models()
    choices = json.load(open(ROOT / "model_choices.JSON"))
    for sector in report_sectors(all_models):
        def warn(msg, sector=sector):
            print(f"  {sector}: {msg}")
        panels = bt.load_sector(sector)
        pick = {choices.get(sector, {}).get(r): p for r, p in (("First", "#1"), ("Second", "#2"))}
        rows, checks, common_done = [], [], False
        for name, model in all_models[sector].items():
            annual, holdings, _ = bt.run_sector(sector, model, panels)
            if not common_done:  # the universe doesn't depend on the model
                values, resolved, c = sector_paths(sector, panels[0], annual, warn)
                rows += [{"model": "all", "pick": "", "series": bt.SERIES[k], "date": d, "value": v}
                         for k, vals in values.items() for d, v in vals]
                checks += c
                common_done = True
            values, c = model_paths(annual, holdings, resolved, warn)
            rows += [{"model": name, "pick": pick.get(name, ""), "series": bt.SERIES[k], "date": d, "value": v}
                     for k, vals in values.items() for d, v in vals]
            checks += [{"model": name, **x} for x in c]
            print(f"{sector} {name} done", flush=True)
        rows = pd.DataFrame(rows)
        rets, cal = tables(rows)
        check = pd.DataFrame(checks)
        check["diff"] = check["path_return"] - check["backtest_return"]
        print(f"{sector}: largest gap to backtest_annual {check['diff'].abs().max():.2f} points")
        dest = Path(__file__).resolve().parent / f"{slug(sector)}_quarterly_{annual['start'].iloc[-1].year}"
        dest.mkdir(exist_ok=True)
        rows.assign(date=rows["date"].dt.date).to_csv(dest / "quarterly_values.csv", index=False)
        rets.to_csv(dest / "quarterly_returns.csv", index=False)
        cal.to_csv(dest / "calendar_returns.csv", index=False)
        check.round(3).to_csv(dest / "quarterly_check.csv", index=False)


if __name__ == "__main__":
    main()

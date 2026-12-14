"""
Annual-rebalance backtest of each sector's candidate models (models.JSON).

Each year the in-index companies are ranked on their Q4 data and held from the end
of Q1 (31 March) for one year, the same window as the panel's Fwd_Return_1Yr for a
Q4 row. Portfolios, all total returns:
  - Top 20%: the best scores, equal weight.
  - Bottom 20%: the worst scores, equal weight.
  Both hold the same number of companies every year in a sector: HOLD_SHARE (20%) of
  the sector's smallest yearly universe, rounded half up (e.g. 52 companies -> 10), so
  a portfolio never holds more than a fifth of any year's universe, matching the
  quintile buckets the models are tested on.
  - Sector: every company in the year's universe, equal weight and market-cap weight.
  - S&P 500: SPY over the same window.

Scores are each model's weighted average bucket (models_cfg.score: quintiles, 1 = best).
Quintile scores tie often, so ties are broken by the same model on percentile ranks
(PanelPrep with 100 buckets).

Universe: in-index companies whose Q4 report was filed by the start date (the panel
leaves the forward return blank otherwise). A blank return is checked against the
company's dividend-adjusted daily prices: if it traded at the start but stopped
before the end (acquired or delisted), it is held to its last close and the
proceeds are then invested in SPY to the end, as the panel's forward returns do;
if it traded through the end, its report wasn't filed in time and it is left
out of that year; if it has no price at the start, it is left out too. Every such
case is listed in backtest_missing.csv. The daily prices come from
sp_return_history.csv when it exists (return_history.py; no FMP key needed), else
from FMP.

The chosen models were picked on data covering these years, so this is an
in-sample illustration of the model, not an out-of-sample test.

Run from the project root:
    python reports/backtest.py
Writes reports/<sector>_backtest_<last start year>/ for every sector in
models.JSON (or only REPORT_SECTOR when it is set), one row set per model (column "model"; git-ignored, like the other
report CSVs).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import return_history  # noqa: E402
from common import report_sectors, slug  # noqa: E402
from models_cfg import Model, label, load_models, score  # noqa: E402
from panel_prep import PanelPrep  # noqa: E402

FIRST_PERIOD = "2011Q4"
HOLD_SHARE = 0.2        # each portfolio holds this share of the sector's smallest yearly universe
RETURN = "Fwd_Return_1Yr.Y"
EXCESS = "Fwd_Excess_Return_1Yr.Y"
STALE_DAYS = 7          # a close more than this many days before a date doesn't count as on it
_prices: dict[str, pd.Series] = {}


def close_on(px: pd.Series, date: pd.Timestamp) -> float | None:
    before = px[px.index <= date]
    return before.iloc[-1] if len(before) and (date - before.index[-1]).days <= STALE_DAYS else None


def _daily(ticker: str) -> pd.Series:
    """Dividend-adjusted closes: from sp_return_history.csv when it exists, else from FMP."""
    if ticker not in _prices:
        if return_history.available():
            _prices[ticker] = return_history.closes(ticker, "Adj_Close")
            return _prices[ticker]
        from fmp_call import _fetch_daily_prices  # needs fmp_key.txt
        try:
            _prices[ticker] = _fetch_daily_prices(ticker, return_history.START, adjusted=True).dropna()
        except Exception:  # no price history at FMP for this ticker
            _prices[ticker] = pd.Series(dtype=float)
    return _prices[ticker]


def resolve_missing(ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> tuple[str, float | None]:
    """Why a forward return is blank, and the return to use (None = leave the company out)."""
    px = _daily(ticker)
    p0 = close_on(px, start)
    if p0 is None:
        return "no price at start", None
    if close_on(px, end) is not None:
        return "not filed by start", None
    held = px[(px.index > start) & (px.index <= end)]
    if not len(held):
        return "no price after start", None
    spy = _daily("SPY")
    growth = close_on(spy, end) / close_on(spy, held.index[-1])  # proceeds invested in SPY to the end
    return f"stopped trading {held.index[-1]:%Y-%m-%d}", (held.iloc[-1] / p0 * growth - 1) * 100


def load_sector(sector: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The sector's panel in quintiles (as tested) and in percentiles (for tie-breaks)."""
    return (PanelPrep(sectors=[sector], target=None).prepare(),
            PanelPrep(sectors=[sector], target=None, n_buckets=100).prepare())


def run_sector(sector: str, model: Model, panels: tuple[pd.DataFrame, pd.DataFrame] | None = None):
    d5, d100 = panels or load_sector(sector)
    d5 = d5.copy()
    d5["score"], d5["score_pct"] = score(d5, model, 5), score(d100, model, 100).reindex(d5.index)
    periods = d5.index.get_level_values("Period")
    years, missing = [], []
    for p in sorted(set(periods[(periods.quarter == 4) & (periods >= pd.Period(FIRST_PERIOD, "Q"))])):
        rows = d5.xs(p, level="Period").copy()
        spy = (rows[RETURN] - rows[EXCESS]).dropna()
        if spy.empty:  # the window hasn't ended yet
            continue
        start, end = (p + 1).end_time.normalize(), (p + 5).end_time.normalize()
        for t in rows.index[rows[RETURN].isna()]:
            reason, r = resolve_missing(t, start, end)
            rows.loc[t, RETURN] = r
            missing.append({"start": start.date(), "ticker": t, "reason": reason, "return_used": r})
        years.append((start, end, rows[rows[RETURN].notna()].sort_values(["score", "score_pct"]), spy))
    n_hold = hold_size(min(len(u) for _, _, u, _ in years))
    annual, holdings = [], []
    for start, end, u, spy in years:
        top, bottom = u.head(n_hold), u.tail(n_hold)[::-1]
        cap = u["Mkt_Cap.D"].where(u["Mkt_Cap.D"] > 0)
        annual.append({
            "window": f"{start:%b %Y} – {end:%b %Y}", "start": start.date(), "end": end.date(), "companies": len(u),
            "n_hold": n_hold, "top": top[RETURN].mean(), "bottom": bottom[RETURN].mean(),
            "sector_ew": u[RETURN].mean(), "sector_cw": (u[RETURN] * cap).sum() / cap.sum(),
            "sp500": spy.median()})
        for side, g in ((SERIES["top"], top), (SERIES["bottom"], bottom)):
            for i, (t, r) in enumerate(g.iterrows(), 1):
                holdings.append({"start": start.date(), "side": side, "position": i, "ticker": t,
                                 "industry_group": r["Industry_Group.D"], "score": r["score"], "return": r[RETURN]})
    annual = pd.DataFrame(annual)
    return annual, pd.DataFrame(holdings), pd.DataFrame(missing)


def hold_size(smallest_universe: int) -> int:
    """Companies in each portfolio: HOLD_SHARE of the smallest yearly universe, rounded half up."""
    return max(1, int(np.floor(HOLD_SHARE * smallest_universe + 0.5)))


SERIES = {"top": "Top 20%", "bottom": "Bottom 20%", "sector_ew": "Sector (equal weight)",
          "sector_cw": "Sector (cap weight)", "sp500": "S&P 500"}


def summarize(annual: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    growth = [{"date": annual["start"].iloc[0], "series": SERIES[k], "value": 100.0} for k in SERIES]
    rows = []
    for k, name in SERIES.items():
        g = 100 * (1 + annual[k] / 100).cumprod()
        growth += [{"date": e, "series": name, "value": v} for e, v in zip(annual["end"], g)]
        peak = np.maximum.accumulate(np.r_[100.0, g.to_numpy()])
        rows.append({"series": name, "years": len(annual), "end_value": g.iloc[-1],
                     "cagr": ((g.iloc[-1] / 100) ** (1 / len(annual)) - 1) * 100,
                     "mean_annual": annual[k].mean(), "stdev_annual": annual[k].std(),
                     "best_year": annual[k].max(), "worst_year": annual[k].min(),
                     "max_drawdown": ((np.r_[100.0, g.to_numpy()] / peak).min() - 1) * 100,
                     "years_beat_sector_ew": int((annual[k] > annual["sector_ew"]).sum()) if k != "sector_ew" else None,
                     "years_beat_sp500": int((annual[k] > annual["sp500"]).sum()) if k != "sp500" else None})
    return pd.DataFrame(rows), pd.DataFrame(growth)


def main() -> None:
    all_models = load_models()
    for sector in report_sectors(all_models):
        models = all_models[sector]
        panels = load_sector(sector)
        out = {k: [] for k in ("annual", "holdings", "summary", "growth")}
        for name, model in models.items():
            annual, holdings, missing = run_sector(sector, model, panels)
            summary, growth = summarize(annual)
            for k, df in zip(out, (annual, holdings, summary, growth)):
                out[k].append(df.assign(model=name)[["model", *df.columns]])
            print(f"\n{sector} {name}: {label(model)} ({annual['window'].iloc[0]} to {annual['window'].iloc[-1]}, "
                  f"top/bottom {annual['n_hold'].iloc[0]} of {annual['companies'].min()}-{annual['companies'].max()})")
            print(summary[["series", "end_value", "cagr", "stdev_annual", "worst_year", "max_drawdown",
                           "years_beat_sector_ew", "years_beat_sp500"]].round(1).to_string(index=False))
        # The universe and its missing returns don't depend on the model, so the last run's list stands for all.
        print("missing returns:", missing["reason"].str.split().str[0].value_counts().to_dict() if len(missing) else {})
        dest = Path(__file__).resolve().parent / f"{slug(sector)}_backtest_{annual['start'].iloc[-1].year}"
        dest.mkdir(exist_ok=True)
        for k, frames in out.items():
            pd.concat(frames).round(3).to_csv(dest / f"backtest_{k}.csv", index=False)
        missing.round(3).to_csv(dest / "backtest_missing.csv", index=False)


if __name__ == "__main__":
    main()

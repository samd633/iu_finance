"""
Prices and company names saved next to the panel, so every report runs from
sp500_panel.csv and sp_return_history.csv alone, without an FMP key.

sp_return_history.csv, one row per ticker and date:
  Ticker             the panel's ticker
  Name               the company name (FMP profile), for top_ranked.py
  Date               a trading day (blank on the one row of a ticker FMP has no
                     prices for)
  Adj_Close          FMP's dividend-adjusted close for the ticker, as backtest.py
                     fetches it (used for companies that stopped trading)
  Repaired_Adj_Close the dividend-adjusted close as the panel uses it:
                     PRICE_OVERRIDES symbol and price_repair (quarterly_paths.py)

Tickers: every company in the index at any period of the panel (the backtest
universes and the latest top-ranked lists), and SPY.

Dates: the reports only ask for the last close on or before a quarter-end, and
for SPY on any day, so each ticker keeps its last trading day in every calendar
quarter and SPY keeps every day. That gives the reports the same answers as the
full daily history at a fraction of the size.

Build it after index_panel.py (needs fmp_key.txt), from the project root:
    python return_history.py
backtest.py, quarterly_paths.py and top_ranked.py read the file whenever it
exists and fetch from FMP otherwise. Rebuild it whenever the panel is rebuilt.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
HISTORY_FILE = ROOT / "sp_return_history.csv"
PANEL_FILE = ROOT / "sp500_panel.csv"
START = "2011-01-01"
BENCHMARK = "SPY"
COLUMNS = ("Adj_Close", "Repaired_Adj_Close")

_history: dict | None = None


def available() -> bool:
    return HISTORY_FILE.exists()


def _load() -> dict:
    global _history
    if _history is None:
        if PANEL_FILE.exists() and PANEL_FILE.stat().st_mtime > HISTORY_FILE.stat().st_mtime:
            print(f"warning: {PANEL_FILE.name} is newer than {HISTORY_FILE.name}; "
                  "rebuild it with python return_history.py", flush=True)
        df = pd.read_csv(HISTORY_FILE, parse_dates=["Date"], keep_default_na=False,
                         na_values={"Date": [""], "Adj_Close": [""], "Repaired_Adj_Close": [""]})
        priced = df[df["Date"].notna()]
        _history = {col: {t: g.set_index("Date")[col].dropna() for t, g in priced.groupby("Ticker")}
                    for col in COLUMNS}
        _history["Name"] = df.groupby("Ticker")["Name"].first().to_dict()
    return _history


def closes(ticker: str, column: str) -> pd.Series:
    """The saved closes of ticker (empty if it has none, as when FMP has no history)."""
    return _load()[column].get(ticker, pd.Series(dtype=float))


def name(ticker: str) -> str | None:
    """The saved company name ("" if FMP has none; None if the ticker isn't in the file)."""
    return _load()["Name"].get(ticker)


def _quarter_last(px: pd.Series) -> pd.Series:
    """The last trading day of every calendar quarter."""
    return px.groupby(px.index.to_period("Q")).tail(1) if len(px) else px


def _fetch(ticker: str) -> pd.DataFrame:
    from fmp_call import API_KEY, FMP_BASE, PRICE_OVERRIDES, _fetch_daily_bars, _fetch_daily_prices, _get_json
    from price_repair import repair_adjusted
    try:  # as backtest._daily
        adj = _fetch_daily_prices(ticker, START, adjusted=True).dropna()
    except Exception:
        adj = pd.Series(dtype=float)
    try:  # as quarterly_paths._daily_repaired
        sym, first, last = PRICE_OVERRIDES.get(ticker, (ticker, None, None))
        full = _fetch_daily_bars(sym, START, False)["close"].loc[first:last]
        radj = _fetch_daily_bars(sym, START, True)["close"].loc[first:last]
        rep = repair_adjusted(ticker, radj, full)[0].dropna()
    except Exception:
        rep = pd.Series(dtype=float)
    # as top_ranked's FMP lookup
    records = _get_json(f"{FMP_BASE}/profile", {"symbol": ticker, "apikey": API_KEY})
    company = records[0].get("companyName", "") if records else ""
    if ticker != BENCHMARK:
        adj, rep = _quarter_last(adj), _quarter_last(rep)
    parts = {k: s for k, s in (("Adj_Close", adj), ("Repaired_Adj_Close", rep)) if len(s)}
    if not parts:  # no price history at FMP: one row for the name
        return pd.DataFrame({"Ticker": [ticker], "Name": [company], "Date": [pd.NaT]})
    out = pd.concat(parts, axis=1).reindex(columns=list(COLUMNS))
    out.index.name = "Date"
    return out.reset_index().assign(Ticker=ticker, Name=company)


def main() -> None:
    panel = pd.read_csv(PANEL_FILE, usecols=["Ticker", "In_Index.D"])
    tickers = sorted(set(panel.loc[panel["In_Index.D"].eq("Y"), "Ticker"]) - {BENCHMARK}) + [BENCHMARK]
    print(f"{len(tickers)} tickers", flush=True)
    with ThreadPoolExecutor(4) as pool:
        parts = list(pool.map(_fetch, tickers))
    out = pd.concat(parts, ignore_index=True)
    out = out[["Ticker", "Name", "Date", *COLUMNS]].sort_values(["Ticker", "Date"])
    out["Date"] = out["Date"].dt.strftime("%Y-%m-%d")
    out.to_csv(HISTORY_FILE, index=False)
    empty = sorted(set(out.loc[out["Date"].isna(), "Ticker"]))
    print(f"wrote {HISTORY_FILE.name}: {len(out)} rows, {out['Ticker'].nunique()} tickers; "
          f"no price history for {len(empty)}: {empty}")


if __name__ == "__main__":
    main()

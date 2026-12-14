# iu_finance: sector stock-ranking models

Quantitative ranking models for S&P 500 companies, one set per GICS-style sector.
Every quarter, each company's fundamentals are turned into metrics (growth, value,
quality, sentiment, momentum). Each metric is ranked into quintile buckets within
its sector (or industry group), and a model's score is the weighted average of
its metrics' buckets. Models are judged by how well that score lines up with the
next year's total return (the information coefficient, IC), from 2011Q4 to 2025Q2.

Nine sectors have candidate models: Technology, Healthcare, Industrials,
Consumer Cyclical, Consumer Defensive, Energy, Utilities, Basic Materials and
Communication Services. Financial Services has its own metrics and industry
groups, but no model was adopted (see "Sectors" below). Real Estate is left out.

## Pipeline

| Step | What | Code | Output |
|---|---|---|---|
| 1 | S&P 500 membership history: every company in the index at any point from 2011Q4, and when it joined and left (a published constituent history, with a local fallback copy, and Wikipedia's current list) | `sp_membership.py` | `sp500_history_local.csv` |
| 2 | Company data from Financial Modeling Prep (statements, prices, estimates, analyst grades), turned into the fields and metrics defined in `metrics.JSON`. Quarters FMP reports wrongly are repaired first (below) | `fmp_call.py`, `statement_repair.py`, `price_repair.py` | cached in `fmp_cache.sqlite` |
| 3 | The panel: one row per company and quarter, with every metric, the forward returns and index membership | `python index_panel.py` | `sp500_panel.csv`, `sp500_panel_audit.csv`, `sp500_panel_exclusions.csv`, `sp500_panel_repairs.csv` |
| 3b | The company names and daily prices the step 9 reports use, saved so every report runs without an FMP key | `python return_history.py` | `sp_return_history.csv` |
| 4 | Panel preparation: sector overrides, exclusions, industry groups, quintile ranks per period (within sector or industry group), missing ranks filled (middle bucket, or bottom under `Bottom_If`) | `panel_prep.py` (used by every report) | in memory |
| 5 | Single-metric test: each metric's IC on its own | `reports/factor_ic.py` | `reports/<sector>_factor_ic_2025Q2/` |
| 6 | Model search: beam search over metric combinations (one per family, nested rule, holdout and walk-forward) | `reports/beam_ic.py` | `reports/<sector>_beam_ic_2025Q2*/` |
| 7 | Add-on tests: does one more metric improve a chosen model? Per sector (`addon_ic.py`) or the same metric across every sector (`addon_pooled_ic.py`) | `reports/addon_ic.py`, `reports/addon_pooled_ic.py` | `reports/<sector>_addon_ic_2025Q2*/`, `reports/pooled_addon_ic_2025Q2_*/` |
| 8 | Chosen models are written into `models.JSON` (candidates A-D per sector) and the #1/#2 picks into `model_choices.JSON` | by hand | |
| 9 | Results of the chosen models: IC report, top-ranked companies today, annual backtest, and the backtest's quarter-end and calendar-year returns | `reports/model_ic.py`, `reports/top_ranked.py`, `reports/backtest.py`, `reports/quarterly_paths.py` | `reports/<sector>_model_ic_2025Q2/`, `_top_ranked_<period>/`, `_backtest_2025/`, `_quarterly_2025/` |

`python reports/run_all.py` reruns steps 5 and 9 for every sector (step 6 and 7
runs are listed per sector in `reports/README.md`).

### Data repairs

FMP's quarterly data has errors that trailing-12-month figures carry into four
quarters and five-year averages into years. `statement_repair.py` and
`price_repair.py` fix them, and `sp500_panel_repairs.csv` lists every one:

- **Statements.** Some quarters hold the year-to-date total, or a figure with a
  prior total subtracted (Whole Foods' first-quarter depreciation was negative).
  Each fiscal year is checked against the annual statement, and changed only if
  most of the statement's lines show the same error, so restated annual figures
  aren't mistaken for one.
- **Share counts.** Some quarters aren't adjusted for later splits although the
  prices are (Walmart in four quarters, Whole Foods before July 2013, Reynolds,
  Sempra, Celgene, W.R. Berkley). The companies and factors are listed in
  `SHARE_FACTORS`, because a jump in shares can also be a merger. One or two
  quarters far off the level on both sides, or zero, take the neighbors' average.
- **Half-year reports.** A company FMP has only every six months gets a year from
  two reports. The one case was Coca-Cola Enterprises (CCEP), which is now left
  out (below).
- **Signs.** A quarter of capital spending or dividends paid above zero, or of
  stock compensation below zero (NXP's capex, Phillips 66's first dividends),
  takes the alternative line (`investmentsInPropertyPlantAndEquipment`,
  `netDividendsPaid`) if that has the right sign and size, else the average of
  the quarters around it.
- **Balance sheets.** A quarter whose total assets are zero, far from the
  liabilities-and-equity total, or far off the level of both neighboring quarters
  (Reynolds 2011-12, Baker Hughes 2017) is dropped, so its metrics are missing.
- **Prices.** FMP treats spin-offs as splits and divides the closes before them by
  the ratio (Abbott before AbbVie by 2.08, Corteva before 2026 by 6.7), while the
  share counts are only adjusted for real splits; that is undone, so market caps
  and valuation ratios before a spin-off are right. Splits missing from the
  closes (Frontier, R.R. Donnelley) and Aetna's halved closes are corrected. Where
  the dividend-adjusted close jumps on a day the close doesn't (Mondelez at the
  Kraft spin-off, Danaher at Fortive's), the close's return is used, so one-year
  returns across the date aren't inflated.

Where FMP's history under a ticker belongs to another company, or can't be made
comparable, the rows are left out: `MANUAL_EXCLUDE` and `MANUAL_DROP` in
`index_panel.py`. Decisions so far:

- **Coca-Cola Enterprises (CCEP), excluded.** In the index until its 2016 merger
  into Coca-Cola European Partners. FMP has only the successor's IFRS restatement
  of its history, every six months and in euros, against a dollar price: its
  valuation ratios were 10-28% too low, and it was missing from every other
  quarter. It is 9 Consumer Defensive index rows, so it was dropped rather than
  converted.
- **Reynolds American (RAI), rows before 2015Q2 dropped.** FMP's dividend-adjusted
  closes are zero before September 2015 and it has no dividend history, so those
  rows have no forward return. Later rows, through the 2017 takeover by BAT, stay.
- Spectra Energy (SE), Anadarko (APC) after 2019, ViacomCBS (VIAC) after 2019, FMC
  Technologies (FTI) before 2017 and T-Mobile (TMUS) 2012Q2-2013Q4: FMP's data is
  another company's.

SW (Smurfit Westrock, statements in euros before 2024) and CRH (before 2020) stay:
only their 3- and 5-year lookbacks reach the euro years.

FMP has no usable prices for 14 former members, under their own, old or
bankruptcy symbols: Red Hat, Scripps Networks, Time Warner Cable, Baxalta, Noble
Energy, Chesapeake (before 2021), Denbury, Mallinckrodt, Precision Castparts, Pall,
Altaba, and Nielsen, Allergan and ADT for part of their time in the index (about
260 index rows). Their rows have no market cap or forward return, so they are left
out of the IC tests and the backtest. Communication Services loses 5.9% of its rows
and Energy 4.6%, other sectors 1% or less. Filling them would need another source
of delisted prices.

## Configuration files

| File | Holds |
|---|---|
| `metrics.JSON` | Every field (statement line, price or formula) and metric: formula, direction (higher/lower is better), how it is standardized (universe, sector or industry group), family, the optional `Bottom_If` rule for missing values, and the optional `Sectors` list for metrics used only in some sectors (the bank metrics: blank elsewhere). Plain JSON, loaded with `metrics_cfg.load_metrics_cfg()` (which also tolerates full-line `//` comments). |
| `industry_groups.JSON` | Industry groups per sector (FMP industries rolled up; single tickers placed by hand). A sector not listed is one group. |
| `models.JSON` | Each sector's candidate models A-D: metrics, weights (1 or 1/2) and whether a metric is used reversed. Read by `models_cfg.py`. |
| `model_choices.JSON` | The #1 and #2 model of each sector. |
| `fmp_key.txt` | FMP API key (not in git). Needed only to rebuild the data files (`index_panel.py`, `return_history.py`); the reports run from `sp500_panel.csv` and `sp_return_history.csv`. |

`panel_prep.py` also holds `SECTOR_OVERRIDES` (companies moved to the sector that
fits their business, e.g. Alphabet and Meta to Technology) and `EXCLUDED_SECTORS`.

## Report settings

Reports run from the project root. Settings are environment variables
(bash: `REPORT_SECTOR=Energy python reports/model_ic.py`; PowerShell:
`$env:REPORT_SECTOR = "Energy"` first).

| Variable | Reports | Effect |
|---|---|---|
| `REPORT_SECTOR` | all | Sector to report (default Technology). `top_ranked.py`, `backtest.py` and `run_all.py` cover every sector in `models.JSON` unless it is set. |
| `BEAM_MIN_SINGLE_T` | beam_ic | Only search metrics whose own IC t is at least this (e.g. 1). |
| `BEAM_HALF_WEIGHT=1` | beam_ic | Also try each metric at weight 1/2. |
| `BEAM_MAX_SIZE` | beam_ic | Largest model (default 5 metrics). |
| `BEAM_EXCLUDE_FAMILIES`, `BEAM_EXCLUDE_METRICS` | beam_ic | Leave families or metrics (with their horizon versions) out. |
| `BEAM_EXCLUDE_TAG` | beam_ic | Short output-folder tag when the excluded list is long. |
| `BEAM_REQUIRE_FAMILIES` | beam_ic | Only models holding one of these families. |
| `BEAM_FLIP_FAMILIES` | beam_ic | Also try these families reversed (investment, leverage, R&D and momentum always are). |
| `ADDON_GROUPS` | addon_ic, addon_pooled_ic | Categories the add-ons come from (addon_ic default Value,Momentum; pooled default Sentiment). |
| `ADDON_MODELS` | addon_ic, addon_pooled_ic | `first` / `second` (from `model_choices.JSON`) or model letters; addon_ic default all. |

Windows, splits and statistics shared by every report are in `reports/common.py`.

## Conventions

- Panel column suffixes: none = predictor metric, `.Y` = target (forward
  returns), `.D` = metadata, `.B` = `Bottom_If` flag. `PanelPrep` adds `.R`
  (quintile bucket, 1 = best) and `.F` (1 = rank was filled).
- Forward returns run from the end of the quarter after the report (QE1) for 1, 3
  or 5 years, on dividend-adjusted closes. A company acquired or delisted in the
  window is held to its last close and the proceeds then earn SPY's return to the
  end (`AfterDelisting` in `metrics.JSON`), so takeovers count instead of dropping
  out; the backtest uses the same rule.
- `~` before a metric means it is used reversed.
- IC t-stats use Newey-West standard errors (3 lags), since 1-year returns
  sampled quarterly overlap.
- Commits go directly to `main`.

## Sectors

- Financial Services: 23 bank/insurer metrics (book yields, TCE/TA, AOCI, ROTE,
  efficiency, net interest margin) and four industry groups (Banks, Insurance,
  Capital Markets, Payments & Data). Single-metric ICs were weak and searched
  models failed walk-forward, so no model was adopted (2026-11-27).
- Real Estate: excluded (REIT accounts don't fit the metrics).

## Re-running a sector from scratch

A complete walkthrough, from a fresh checkout to an updated dashboard. Every
command runs from the project root (the folder holding this README): the code
opens `metrics.JSON`, the data files and `fmp_key.txt` by relative path.

There are two ways to run it:

- **From the two data files, no FMP key needed.** Put `sp500_panel.csv` and
  `sp_return_history.csv` in the project root (they are not in git: get them
  from the project owner; see "The panel snapshot" below). Then do step 1
  without the key line, skip step 2, and run steps 3-6. This reproduces every
  documented result exactly, including the backtests and the top-ranked lists.
- **From scratch, with a paid FMP key.** Steps 1-6 in full: step 2 rebuilds both
  files from FMP, which brings in new quarters and FMP's revisions.

Steps 4 (beam search) and the add-on tests in `reports/README.md` also run from
the two files alone. Commands are shown for PowerShell on Windows, where the project was built; in bash, set a
variable on the same line instead (`REPORT_SECTOR=Energy python ...`). Sector
names are spelled as in `models.JSON`: `Technology`, `Healthcare`, `Industrials`,
`Consumer Cyclical`, `Consumer Defensive`, `Energy`, `Utilities`,
`Basic Materials`, `Communication Services`.

### 0. What you need

- **Python 3.11** (the project was built on 3.11.0) and the packages in
  `requirements.txt`.
- **To rebuild the data only (step 2): a Financial Modeling Prep (FMP) API key,
  on a paid plan.** The panel uses
  quarterly income, balance-sheet and cash-flow statements reaching back about
  eight years before 2011Q4, daily prices (raw and dividend-adjusted, including
  delisted companies), company profiles, earnings, analyst grades, splits and
  the symbol-change list. The free tier doesn't cover that history.
- **Internet access**, for step 2 only: FMP, the S&P 500 constituent history on
  GitHub (`fja05680/sp500`) and Wikipedia's S&P 500 list. Steps 3-5 run offline
  from the two data files.
- **The data files, `sp500_panel.csv` and `sp_return_history.csv`**, to reproduce
  the documented numbers exactly (see "The panel snapshot" below). Otherwise you
  build new ones in step 2. Every report reads them:

| File | Read by |
|---|---|
| `sp500_panel.csv` | every report (through `panel_prep.py`): metrics, forward returns, index membership, sectors, market caps |
| `sp_return_history.csv` | `top_ranked.py` (company names), `backtest.py` and `quarterly_paths.py` (daily prices) |

Without `sp_return_history.csv`, those three scripts fetch the same data from FMP
instead, which needs `fmp_key.txt`. With it, no script in `reports/` calls FMP.

What git does **not** hold (ignored as data or secrets), and how each is made:

| File | Made by |
|---|---|
| `fmp_key.txt` | you: the API key alone, on one line |
| `sp500_panel.csv` and `sp500_panel_*.csv` | step 2 (`index_panel.py`) |
| `sp_return_history.csv` | step 2 (`return_history.py`): the prices and company names the reports use |
| `sp500_history_local.csv` | step 2: a copy of the GitHub constituent history, saved on each successful download and used when the download fails |
| `fmp_cache.sqlite` | any run: FMP answers, kept for a day |
| `reports/<sector>_*/*.csv` | steps 3 and 4 |
| `docs/` (the paper, tables workbook and decks) | by hand from the CSVs (step 5); kept locally, not in the repo |

### 1. Set up

```
python -m venv .venv
.venv\Scripts\Activate.ps1          # bash: source .venv/bin/activate
pip install -r requirements.txt
Set-Content fmp_key.txt "<your FMP key>"   # only to rebuild the data (step 2)
```

If PowerShell refuses to run `Activate.ps1`, allow local scripts for your user
once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

### 2. Rebuild the data (needs the FMP key; skip to reproduce the documented numbers)

```
python index_panel.py
python return_history.py
```

One run builds every sector, from 2011Q4 to the latest quarter (there is no
one-sector build). It takes about 30 minutes when FMP's answers are already in
`fmp_cache.sqlite`, and much longer from an empty cache: FMP limits calls per
minute and the code waits and retries when it is told to. It writes:

- `sp500_panel.csv`: one row per company and quarter (the input to every report);
- `sp500_panel_audit.csv`: every symbol ever in the index and what became of it;
- `sp500_panel_exclusions.csv`, `sp500_panel_repairs.csv`: rows left out, and
  every statement and price repair (see "Data repairs").

`return_history.py` then writes `sp_return_history.csv` (about 10 minutes from
an empty cache): for every company ever in the index in the panel, and SPY, the
company name and the dividend-adjusted closes the reports use (FMP's own, and
the repaired series the panel uses). Each company keeps its last close in every
calendar quarter (the only dates the reports look up) and SPY every day, so the
file is small (a few MB). The reports read it whenever it exists, so always
rebuild it after the panel; they print a warning when the panel file is newer.

Check what it prints at the end: former members it couldn't match to FMP
("Unresolved"), companies dropped, and tickers that failed. A new failure
usually means FMP changed a company's data; the fixes go in `index_panel.py`
(`MANUAL_EXCLUDE`, `MANUAL_DROP`), `sp_membership.py` (symbol changes) or the
repair modules. A rebuilt panel gives slightly different numbers from the
documented ones (FMP revises its data), and a later build adds quarters: the IC
window stays 2011Q4-2025Q2 (`END_PERIOD` in `reports/common.py`), but the
backtest runs to the last 31 March with a full year of returns, so its output
folder name (`_backtest_2025`) moves on with it.

### 3. Rerun the sector's results

```
python reports/run_all.py --sector Energy
```

A few minutes per sector, with no FMP key once `sp500_panel.csv` and
`sp_return_history.csv` are in place. It runs, in order:

| Script | Output folder in `reports/` | What |
|---|---|---|
| `factor_ic.py` | `energy_factor_ic_2025Q2/` | each metric's IC on its own |
| `model_ic.py` | `energy_model_ic_2025Q2/` | candidates A-D: IC, t, eras, holdout, quarterly ICs, metrics, formulas |
| `top_ranked.py` | `energy_top_ranked_<quarter>/` | today's top 20 companies under each model |
| `backtest.py` | `energy_backtest_2025/` | annual backtest, Mar 2012 to Mar 2026 |
| `quarterly_paths.py` | `energy_quarterly_2025/` | the backtest valued every quarter-end, and calendar-year returns |

The models come from `models.JSON` (candidates A-D) and `model_choices.JSON`
(#1 and #2). `python reports/run_all.py` with no `--sector` reruns every sector.

### 4. Optional: search for the models again

Only needed to re-derive the candidates (for example after a rebuild), not to
reproduce the results. The beam search ran with settings chosen per sector; the
runs behind each sector's models are listed by output folder in
`reports/README.md`, and the folder name gives the settings: `_min_t1` =
`BEAM_MIN_SINGLE_T=1`, `_max3` = `BEAM_MAX_SIZE=3`, `_half` = `BEAM_HALF_WEIGHT=1`,
`_no_<family>` = `BEAM_EXCLUDE_FAMILIES`, comma-separated, with the family
names spelled as in `metrics.JSON` (the folder writes them in lower case:
`_no_payout_no_sales_yield` is `BEAM_EXCLUDE_FAMILIES=Payout,Sales_Yield`; a
name that isn't a family is a metric, set with `BEAM_EXCLUDE_METRICS`).
For `energy_beam_ic_2025Q2_min_t1`:

```
$env:REPORT_SECTOR = "Energy"; $env:BEAM_MIN_SINGLE_T = "1"
python reports/beam_ic.py
Remove-Item Env:BEAM_*, Env:REPORT_SECTOR      # PowerShell keeps them for the session
```

Choosing candidates A-D from the search, and the #1 and #2 picks, was done by
hand: edit `models.JSON` and `model_choices.JSON`, then rerun step 3.

### 5. Update the documents

The paper (`docs/Sector_Ranking_Models_Methodology - *.docx`) and the tables
workbook (`docs/Sector_Ranking_Models_Tables.xlsx`) are edited by hand from these
CSVs. Each workbook tab's title gives the paper table it feeds. Edit the workbook
in Excel only: saving it with openpyxl drops its charts.

| Workbook tab | CSV |
|---|---|
| T1, T2 (#1 and #2 models), T3 (picks), S.1-S.9 (sector tabs), G2 (IC by era) | `<sector>_model_ic_2025Q2/model_summary.csv` (IC, t, eras, holdout IC); CAGRs from `<sector>_backtest_2025/backtest_summary.csv` |
| T4 (sample sizes) | `<sector>_factor_ic_2025Q2/sample.csv`; industry groups from `industry_groups.JSON` |
| T5 (metric families), Appendix (metric definitions) | `metrics.JSON` |
| T6 (best single metrics) | `<sector>_factor_ic_2025Q2/ic_summary.csv`, Value, Growth and Quality metrics only (`group` column; 125 metrics): counts with `nw_t` >= 2 and >= 1, and the three highest `nw_t` |
| T7, T8 (backtest of the #1 and #2 models), G1 (IC and backtest summary; IC standard error = IC / t) | `<sector>_model_ic_2025Q2/model_summary.csv`, `<sector>_backtest_2025/backtest_summary.csv`, `backtest_annual.csv` |
| G3 (IC by calendar year) | `<sector>_model_ic_2025Q2/model_quarterly.csv` |
| G4 (annual returns), G5 (quarterly returns) | `<sector>_quarterly_2025/calendar_returns.csv`, `quarterly_values.csv`, `quarterly_returns.csv` (Sector CW = the sector at cap weight) |

`model_summary.csv` is rounded to 4 decimals and the backtest CSVs to 3. A
3-decimal figure that falls on a tie (0.1125) has to be rounded from the
unrounded value (recompute it with the code in `model_ic.py`), not from the CSV.

### 6. Refresh the sector's dashboard

Each sector has a results dashboard and a beam-search dashboard (links in
`reports/README.md`). They are private claude.ai artifacts belonging to the
project owner's account, so you need the owner to share them with you as an
editor (or to make your own copies). They don't read the repo: each holds a
copy of the CSVs, one per dataset. A results dashboard has 11 datasets:

| Dataset | File (from step 3) |
|---|---|
| `chosen` | `<sector>_model_ic_2025Q2/model_summary.csv` |
| `chosen_quarterly` | `<sector>_model_ic_2025Q2/model_quarterly.csv` |
| `model_corr`, `model_metrics`, `model_fields`, `model_formulas` | `<sector>_model_ic_2025Q2/model_corr.csv`, `model_metrics.csv`, `model_fields.csv`, `model_formulas.csv` |
| `top_ranked` | `<sector>_top_ranked_<quarter>/top_ranked.csv` |
| `bt_annual`, `bt_growth`, `bt_holdings`, `bt_summary` | `<sector>_backtest_2025/backtest_annual.csv`, `backtest_growth.csv`, `backtest_holdings.csv`, `backtest_summary.csv` |

To refresh it, replace each dataset's file with the new CSV of the same name and
update the dataset's "updated" note. The simplest way is to ask Claude (Claude
Code or the Claude app, with the artifacts connector) in this folder, for example:
"Upload the CSVs in reports/energy_model_ic_2025Q2, energy_top_ranked_2026Q2 and
energy_backtest_2025 to the Energy results dashboard <link>, replacing each
dataset's file, and set each dataset's updated note." Then open the dashboard and
check that the dates and figures changed. A beam-search dashboard is refreshed
the same way from its run's `beam_ic` folder (only needed after step 4).

### The panel snapshot

Every result is computed from `sp500_panel.csv` and `sp_return_history.csv`
(company names and the backtests' prices); neither is in git. The results in
`docs/` and on the dashboards come from the panel built on 2026-12-05 (after the
S&P 500 membership checks and the statement and price repairs) and the price
file built from it on 2026-12-13 (about 2 MB; it gives the same backtest results
as the live FMP prices the documented numbers used). Rebuilding it fetches FMP again,
and FMP revises its data, so a rebuilt panel can move the ICs slightly. To
reproduce the documented numbers, keep both files and pass them on with the code
(git ignores every CSV); with them, no FMP key is needed (see step 0). Rebuild
only to bring in new data.

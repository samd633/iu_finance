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
| 2 | Company data from Financial Modeling Prep (statements, prices, estimates, analyst grades), turned into the fields and metrics defined in `metrics.JSON` | `fmp_call.py` | cached in `fmp_cache.sqlite` |
| 3 | The panel: one row per company and quarter, with every metric, the forward returns and index membership | `python index_panel.py` | `sp500_panel.csv`, `sp500_panel_audit.csv`, `sp500_panel_exclusions.csv` |
| 4 | Panel preparation: sector overrides, exclusions, industry groups, quintile ranks per period (within sector or industry group), missing ranks filled (middle bucket, or bottom under `Bottom_If`) | `panel_prep.py` (used by every report) | in memory |
| 5 | Single-metric test: each metric's IC on its own | `reports/factor_ic.py` | `reports/<sector>_factor_ic_2025Q2/` |
| 6 | Model search: beam search over metric combinations (one per family, nested rule, holdout and walk-forward) | `reports/beam_ic.py` | `reports/<sector>_beam_ic_2025Q2*/` |
| 7 | Add-on tests: does one more metric improve a chosen model? Per sector (`addon_ic.py`) or the same metric across every sector (`addon_pooled_ic.py`) | `reports/addon_ic.py`, `reports/addon_pooled_ic.py` | `reports/<sector>_addon_ic_2025Q2*/`, `reports/pooled_addon_ic_2025Q2_*/` |
| 8 | Chosen models are written into `models.JSON` (candidates A-D per sector) and the #1/#2 picks into `model_choices.JSON` | by hand | |
| 9 | Results of the chosen models: IC report, top-ranked companies today, annual backtest | `reports/model_ic.py`, `reports/top_ranked.py`, `reports/backtest.py` | `reports/<sector>_model_ic_2025Q2/`, `_top_ranked_<period>/`, `_backtest_2025/` |

`python reports/run_all.py` reruns steps 5 and 9 for every sector (step 6 and 7
runs are listed per sector in `reports/README.md`).

## Configuration files

| File | Holds |
|---|---|
| `metrics.JSON` | Every field (statement line, price or formula) and metric: formula, direction (higher/lower is better), how it is standardized (universe, sector or industry group), family, and the optional `Bottom_If` rule for missing values. Plain JSON, loaded with `metrics_cfg.load_metrics_cfg()` (which also tolerates full-line `//` comments). |
| `industry_groups.JSON` | Industry groups per sector (FMP industries rolled up; single tickers placed by hand). A sector not listed is one group. |
| `models.JSON` | Each sector's candidate models A-D: metrics, weights (1 or 1/2) and whether a metric is used reversed. Read by `models_cfg.py`. |
| `model_choices.JSON` | The #1 and #2 model of each sector. |
| `fmp_key.txt` | FMP API key (not in git). |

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

## Setup

```
pip install -r requirements.txt
```
Put an FMP API key in `fmp_key.txt`. `python index_panel.py` rebuilds the panel
(slow from an empty cache; FMP responses are cached in `fmp_cache.sqlite` for a day).

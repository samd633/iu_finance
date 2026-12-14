# Reports

Analyses of the prepared panel (`panel_prep.PanelPrep`). Run from the project
root; each script writes CSVs to a subfolder here. The CSVs are git-ignored, so
rerun a script to regenerate them. Every script runs from two data files in the
project root, with no FMP key: `sp500_panel.csv` (`index_panel.py`) and
`sp_return_history.csv` (`return_history.py`: company names for top_ranked, daily
prices for backtest and quarterly_paths). Without the second file those three
scripts fetch the same data from FMP, which needs `fmp_key.txt`. Shared windows and statistics are in
`common.py`; settings (`REPORT_SECTOR`, `BEAM_*`, `ADDON_*`) are listed in the
top-level README.

## Scripts

| Script | What it does | Output folder |
|---|---|---|
| `factor_ic.py` | IC of every ranked metric on its own vs the 1-year forward return rank: mean IC, Newey-West t, share of positive quarters, IC on unfilled ranks, median return per quintile, correlations of the significant metrics | `<sector>_factor_ic_2025Q2/` |
| `beam_ic.py` | Beam search for 2-5 metric models: top 5 kept at each step, one metric per family, nested rule (a model must beat every smaller model it contains), some families also tried reversed. Run three ways: holdout (search to 2020Q4, test 2021Q4-2025Q2), walk-forward (search rerun each year from 2015Q4), full sample | `<sector>_beam_ic_2025Q2[_options]/` |
| `addon_ic.py` | Each model in `models.JSON` held fixed; one more metric (or a pair) added at weight 1 or 1/2; paired IC gain, adjusted t, eras, holdout, walk-forward. A model at the 5-metric cap swaps its lowest-weight metric instead | `<sector>_addon_ic_2025Q2[_groups][_models]/` |
| `addon_pooled_ic.py` | One add-on (same metric, direction and weight) added to every sector's #1 model; the average IC gain across sectors | `pooled_addon_ic_2025Q2_<groups>_<models>/` |
| `model_ic.py` | Each of a sector's candidate models: full-sample IC and t, nested check, holdout, eras, worst four quarters, each metric's own IC, model similarity, metric formulas and fields | `<sector>_model_ic_2025Q2/` |
| `top_ranked.py` | Top 20 companies under each candidate model in the latest complete quarter, with each metric's value and bucket | `<sector>_top_ranked_<period>/` |
| `backtest.py` | Annual backtest of each candidate model, Mar 2012-Mar 2026: top and bottom 20% (fixed count per sector: a fifth of its smallest yearly universe), equal weight, rebalanced each 31 March on Q4 data, vs the sector (equal and cap weight) and SPY. In-sample: the models were chosen on the same years | `<sector>_backtest_2025/` |
| `quarterly_paths.py` | The backtest's portfolios valued at every quarter-end from daily prices (top and bottom 20% of each candidate model, the sector at equal and cap weight, SPY): quarter-end values, quarterly returns, 31 Dec to 31 Dec calendar-year returns and their CAGR, and a check of each holding year against `backtest_annual.csv` | `<sector>_quarterly_2025/` |
| `run_all.py` | Reruns factor_ic, model_ic, top_ranked, backtest and quarterly_paths for every sector in `models.JSON` (or `--sector`). top_ranked, backtest and quarterly_paths take their company names and prices from `sp_return_history.csv` (`return_history.py`) whenever it exists, so no FMP key is needed | the folders above |
| `common.py` | Shared windows (END_PERIOD 2025Q2, holdout TRAIN_END 2020Q4 with a 3-quarter gap, walk-forward from 2015Q4, eras), Newey-West t, Spearman IC, Bonferroni adjustment | |

## Runs behind each sector's models

Beam-search runs (folder suffixes: `_min_t<x>` = metrics with single t >= x only,
`_max<k>` = at most k metrics, `_no_<family>` = family left out, `_half` = 1/2
weights also tried). The candidate models themselves are in `models.JSON`.

| Sector | Beam-search runs | Add-on runs |
|---|---|---|
| Technology | `technology_beam_ic_2025Q2`, `_no_leverage`, `_no_leverage_min_t0.5` | `technology_addon_ic_2025Q2`, `_second_choice` |
| Healthcare | `healthcare_beam_ic_2025Q2_min_t0.5`, `_min_t1`; variants without asset growth, ROIC or investment, and requiring payout | `healthcare_addon_ic_2025Q2`, `_second_choice` |
| Industrials | `industrials_beam_ic_2025Q2_min_t0.5`, `_min_t1`, `_no_asset_g_rate_min_t0.5` | `industrials_addon_ic_2025Q2`, `_second_choice` |
| Consumer Cyclical | `consumer_cyclical_beam_ic_2025Q2_min_t0.5`, `_no_rd_intensity_min_t0.5`, `_no_eps_growth_min_t1`, `_no_eps_growth_max3_min_t1` | `consumer_cyclical_addon_ic_2025Q2`, `_second_choice` |
| Consumer Defensive | `consumer_defensive_beam_ic_2025Q2_max3_min_t0.5`, `_no_rd_intensity_max3_min_t0.5`, `_no_rd_intensity_no_capx_intensity_max3_min_t1`, `_no_rd_intensity_min_t1`, `_half_no_rd_intensity_min_t1`, `_max3_min_t2`, `_no_rd_intensity_max3_min_t2` (the last two are on the selection dashboard and were rerun 2026-12-05 on the final panel; the rest were rerun 2026-12-03) | |
| Energy | `energy_beam_ic_2025Q2_min_t1`, `_no_payout_no_sales_yield_min_t1`, `_no_payout_no_sales_yield_no_analyst_revisions_min_t1` | |
| Utilities | `utilities_beam_ic_2025Q2_min_t0.5`, `_no_eps_surprise_min_t1` (both on the old panel), `_min_t2`, `_no_analyst_revisions_no_eps_surprise_min_t2`, `_min_t1`, `_no_analyst_revisions_no_eps_surprise_min_t1`, `_no_analyst_revisions_no_eps_surprise_no_payout_yld_min_t1` (run 2026-12-06 on the final panel; the two `_min_t1` runs before it are on the selection dashboard) | |
| Basic Materials | `basic_materials_beam_ic_2025Q2_min_t1`, `_no_analyst_revisions_no_eps_surprise_min_t1`, `_no_analyst_revisions_no_eps_surprise_no_accruals_min_t1` | |
| Communication Services | `communication_services_beam_ic_2025Q2_min_t1`, `_no_analyst_revisions_no_eps_surprise_min_t1`, `_max3_min_t1`, `_no_analyst_revisions_no_eps_surprise_max3_min_t1` (3-metric cap, run 2026-12-10; on the beam dashboard) | |
| Financial Services (no model adopted) | `financial_services_beam_ic_2025Q2_min_t1`, `_fin_fit_min_t1` and their `_flip_...` versions (ROTE and EPS-growth families also tried reversed) | |

Sentiment and momentum on top of every #1 model (2026-11-27; none helps):
`<sector>_addon_ic_2025Q2_sentiment_first`, `_sentiment_momentum_first`, and
`pooled_addon_ic_2025Q2_sentiment_first`, `_momentum_first`.

## Dashboards

Each sector has a results dashboard built from its `model_ic`, `top_ranked`
and `backtest` CSVs:

| Dataset | CSV |
|---|---|
| chosen, chosen_quarterly, model_corr, model_metrics, model_fields, model_formulas | `<sector>_model_ic_2025Q2/model_summary.csv`, `model_quarterly.csv`, `model_corr.csv`, `model_metrics.csv`, `model_fields.csv`, `model_formulas.csv` |
| top_ranked | `<sector>_top_ranked_2026Q2/top_ranked.csv` |
| bt_annual, bt_growth, bt_holdings, bt_summary | `<sector>_backtest_2025/backtest_annual.csv`, `backtest_growth.csv`, `backtest_holdings.csv`, `backtest_summary.csv` |

The beam-search dashboards show one sector's `beam_ic` CSVs (one or two runs).
To refresh a dashboard after rerunning, replace each dataset's file with the new CSV: step 6 of
"Re-running a sector from scratch" in the top-level README. The dashboards are private to the
project owner's claude.ai account; ask the owner for editor access.

| Sector | Candidate model results | Beam-search models |
|---|---|---|
| Technology | https://claude.ai/artifact/67a471YTnZZcy9U7Qkon3t | https://claude.ai/artifact/FuT7KWxs88FYBZTwLVjR4y |
| Healthcare | https://claude.ai/artifact/ABi2W7hTiz6DbtC2n3bT3A | https://claude.ai/artifact/TamNjW7Tjo7WuVCPfwBhVA |
| Industrials | https://claude.ai/artifact/7zs8PtMDLKE46hgvYnZyjB | https://claude.ai/artifact/H56EyKyoqgF5uMpP5bYGNS |
| Consumer Cyclical | https://claude.ai/artifact/GSzwGcwmsD2TzKjiyAT9RK | https://claude.ai/artifact/Mx9k8kVkNgxDVoKneVpbJD |
| Consumer Defensive | https://claude.ai/artifact/9gviV8SmW3Em6QJDYGBaqq | https://claude.ai/artifact/C4pooPeQ2JGKYzBibq4JGs |
| Energy | https://claude.ai/artifact/SuybZk6Zp35F19aqKT1HnA | https://claude.ai/artifact/532UJBBkdcuTX1aHGgfR1X |
| Utilities | https://claude.ai/artifact/AgaTsWToVKvjVEJZrZC3RD | https://claude.ai/artifact/Rz2XFppiYUmZhwbrR8hvui |
| Basic Materials | https://claude.ai/artifact/EdywDr13V1siDFbMDdyCQ9 | https://claude.ai/artifact/QZas8VWsw1eoVAJYDYj4Pa |
| Communication Services | https://claude.ai/artifact/VdXArLSfMx7bEopCtYAURx | https://claude.ai/artifact/YQcLYUPYEZZ5EaLyyguZRh |

Also: Tech metric rankings (single metrics by category), https://claude.ai/artifact/HJs2V32pDWkbRWcwcn6W57.

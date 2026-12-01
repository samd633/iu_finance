"""
Settings and statistics shared by the report scripts.

Sample and testing windows (every report uses the same ones):
  END_PERIOD          last quarter tested: 2025Q2, the last whose 1-year forward
                      return is complete when the panel was built.
  TRAIN_END           holdout split: models are picked on 2011Q4-TRAIN_END and
                      tested on the quarters after GAP_QUARTERS.
  GAP_QUARTERS        1-year returns overlap, so every train/test split leaves this
                      gap: no test return window overlaps a training one.
  WF_FIRST_TRAIN_END, WF_STEP
                      walk-forward: train on everything up to each year-end from
                      WF_FIRST_TRAIN_END, test the next WF_STEP quarters after the gap.
  ERAS                the three sub-periods every report breaks results into.
  NESTED_T            a model must beat every smaller model it contains by a paired
                      Newey-West t above this (NESTED_T_ALTERNATIVES are also tried
                      in walk-forward; None = no nested rule).

Sector: single-sector reports read REPORT_SECTOR (default Technology), e.g.
    REPORT_SECTOR="Consumer Cyclical" python reports/model_ic.py
Reports that cover every sector in models.JSON (top_ranked, backtest) take
REPORT_SECTOR as an optional filter: report_sectors().
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

END_PERIOD = "2025Q2"
TRAIN_END = "2020Q4"
GAP_QUARTERS = 3
WF_FIRST_TRAIN_END = "2015Q4"
WF_STEP = 4               # walk-forward test block and roll, in quarters
ERAS = [("2011Q4-2015Q4", "2015Q4"), ("2016Q1-2020Q4", "2020Q4"), ("2021Q1-2025Q2", END_PERIOD)]
NESTED_T = 0.0            # a model must beat each smaller model it contains by this paired t
NESTED_T_ALTERNATIVES = (2.0, None)  # walk-forward also run with these (None = no nested rule)
NW_LAGS = 3               # Newey-West lags for quarterly ICs of overlapping 1-year returns
SIG_T = 2.0               # |t| counted as significant in factor_ic's correlation table

SECTORS = [os.environ.get("REPORT_SECTOR", "Technology")]
SECTOR_SLUG = "_".join(SECTORS).lower().replace(" ", "_")  # output-folder prefix, e.g. "consumer_cyclical"


def slug(sector: str) -> str:
    """Output-folder prefix of a sector: "Consumer Cyclical" -> "consumer_cyclical"."""
    return sector.lower().replace(" ", "_")


def report_sectors(all_sectors) -> list[str]:
    """The sectors an all-sector report covers: just REPORT_SECTOR when it is set, else all_sectors."""
    only = os.environ.get("REPORT_SECTOR", "").strip()
    if not only:
        return list(all_sectors)
    if only not in all_sectors:
        raise SystemExit(f"REPORT_SECTOR={only!r} has no models in models.JSON")
    return [only]


def nw_t(x: pd.Series, lags: int = NW_LAGS) -> float:
    """Newey-West t-stat of the mean of x."""
    x = x.dropna().to_numpy(float)
    n, e = len(x), x - x.mean()
    s = e @ e / n
    for lag in range(1, lags + 1):
        s += 2 * (1 - lag / (lags + 1)) * (e[lag:] @ e[:-lag]) / n
    return x.mean() / np.sqrt(s / n)


def nw_t_rows(x: np.ndarray, lags: int = NW_LAGS) -> np.ndarray:
    """nw_t of each row of x (rows x quarters, no missing values)."""
    n = x.shape[1]
    e = x - x.mean(axis=1, keepdims=True)
    s = (e * e).sum(axis=1) / n
    for lag in range(1, lags + 1):
        s += 2 * (1 - lag / (lags + 1)) * (e[:, lag:] * e[:, :-lag]).sum(axis=1) / n
    return x.mean(axis=1) / np.sqrt(s / n)


def spearman_rows(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman correlation of each row of `scores` (models x companies) with y."""
    rs = rankdata(scores, axis=1)
    ry = rankdata(y)
    rs -= rs.mean(axis=1, keepdims=True)
    ry -= ry.mean()
    return (rs @ ry) / np.sqrt((rs ** 2).sum(axis=1) * (ry @ ry))


def bonferroni_t(t: np.ndarray, m: np.ndarray) -> np.ndarray:
    """One-sided t-stat after multiplying its p-value by the m models searched (floored at 0)."""
    return np.maximum(norm.isf(np.minimum(1.0, norm.sf(t) * m)), 0.0)

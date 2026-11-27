"""
Pooled add-on test: does one add-on metric improve every sector's chosen model?

The add-on is held the same across sectors: the same metric, direction ("~" =
reversed) and weight w is added to each sector's model from model_choices.JSON
(ADDON_MODELS=first, the default, or second):

    Score = sum(weight x bucket) over the model's metrics + w x add-on bucket

A model already at MAX_METRICS swaps instead: the add-on replaces its
lowest-weight metric (first of ties), as in addon_ic.py. An add-on whose family
a sector's model already holds is left as that sector's model unchanged (gain 0).

For each add-on, each quarter's IC gain (add-on model minus base) is averaged
over the sectors with equal weight, and the key statistic is the Newey-West t of
that pooled gain, Bonferroni-adjusted for the number of add-ons tried. Results
are also given by era, on the holdout split, sector by sector, and in
walk-forward testing: each fold picks the add-on with the best pooled training t
(none unless it exceeds combo_ic.NESTED_T) and scores it on the next year.

Run from the project root:
    ADDON_GROUPS=Sentiment python reports/addon_pooled_ic.py
Writes CSVs to reports/pooled_addon_ic_<end period>_<groups>_<models>/ (git-ignored).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from combo_ic import (END_PERIOD, ERAS, GAP_QUARTERS, NESTED_T, TRAIN_END,  # noqa: E402
                      WF_FIRST_TRAIN_END, WF_STEP, bonferroni_t, nw_t_rows, spearman_rows)
from metrics_cfg import load_metrics_cfg  # noqa: E402
from models_cfg import bucket as model_bucket, label, sector_models  # noqa: E402
from panel_prep import PanelPrep  # noqa: E402

ADDON_GROUPS = tuple(g.strip() for g in os.environ.get("ADDON_GROUPS", "Sentiment").split(",") if g.strip())
ADDON_MODELS = os.environ.get("ADDON_MODELS", "first").strip().lower()
WEIGHTS = (1.0, 0.5)
MAX_METRICS = 5


def sector_ic(sector: str, letter: str, addons: list[tuple[str, float]]):
    """Quarterly IC of the base model (row 0) and each add-on model, plus a note on any swap."""
    model = sector_models(sector)[letter]
    prep = PanelPrep(sectors=[sector], end_period=END_PERIOD)
    d = prep.prepare()
    y = d[f"{prep.target.removesuffix('.Y')}.R.Y"].to_numpy(float)
    n = prep.n_buckets
    family_of = prep.family_map()

    def bucket(m: str) -> np.ndarray:
        if m.startswith("~"):
            r = d[f"{m[1:]}.R"]
            return r.where(d[f"{m[1:]}.F"].eq(1), n + 1 - r).to_numpy(float)
        return d[f"{m}.R"].to_numpy(float)

    parts = [v.weight * model_bucket(d, v, n).to_numpy(float) for v in model]
    base = sum(parts)
    drop = min(range(len(model)), key=lambda i: model[i].weight) if len(model) >= MAX_METRICS else None
    start = base if drop is None else base - parts[drop]
    held = {v.family for v in model}
    scores = [base] + [base if family_of.get(m.lstrip("~")) in held else start + w * bucket(m) for m, w in addons]
    scores = np.stack(scores)

    period = d.index.get_level_values("Period")
    periods = sorted(period.unique())
    ic = np.empty((len(scores), len(periods)))
    for j, p in enumerate(periods):
        rows = np.flatnonzero(period == p)
        ic[:, j] = spearman_rows(scores[:, rows], y[rows])
    assert not np.isnan(ic).any(), f"{sector}: a quarter's IC is undefined"
    note = {"sector": sector, "model": letter, "metrics": label(model),
            "replaces": "" if drop is None else model[drop].key,
            "held_family_addons": [m for m, _ in addons if family_of.get(m.lstrip("~")) in held][:4]}
    return pd.DataFrame(ic, columns=pd.PeriodIndex(periods)), note


def main() -> None:
    cfg = load_metrics_cfg()["Metrics"]
    choices = json.loads((ROOT / "model_choices.JSON").read_text(encoding="utf-8"))
    pick = ADDON_MODELS.capitalize()
    metrics = [x for g in ADDON_GROUPS for m in cfg[g] for x in (m, f"~{m}")]
    addons = [(m, w) for m in metrics for w in WEIGHTS]
    names = [f"{m} (w={w:g})" for m, w in addons]

    ics, notes = {}, []
    for sector, ch in choices.items():
        ic, note = sector_ic(sector, ch[pick], addons)
        ics[sector] = ic
        notes.append(note)
        print(f"{sector}: model {ch[pick]}, {ic.shape[1]} quarters" + (f", add-ons replace {note['replaces']}" if note["replaces"] else ""))

    pidx = sorted(set().union(*(ic.columns for ic in ics.values())))
    pidx = pd.PeriodIndex(pidx)
    # Gain per sector, add-on and quarter (NaN where a sector has no IC that quarter).
    gains = {s: (ic.iloc[1:].to_numpy() - ic.iloc[0].to_numpy()) for s, ic in ics.items()}
    gains = {s: pd.DataFrame(g, columns=ics[s].columns).reindex(columns=pidx).to_numpy() for s, g in gains.items()}
    pooled = np.nanmean(np.stack(list(gains.values())), axis=0)  # add-on x quarter
    base_pooled = np.nanmean(np.stack([ics[s].iloc[0].reindex(pidx).to_numpy() for s in ics]), axis=0)

    train = np.asarray(pidx <= pd.Period(TRAIN_END, "Q"))
    test = np.asarray(pidx > pd.Period(TRAIN_END, "Q") + GAP_QUARTERS)
    t = nw_t_rows(pooled)
    out = pd.DataFrame({
        "addon": names,
        "pooled_gain": pooled.mean(axis=1),
        "pooled_t": t,
        "pooled_t_adj": bonferroni_t(t, len(addons)),
        "pct_quarters_better": (pooled > 0).mean(axis=1),
        "sectors_better": [sum(np.nanmean(g[i]) > 0 for g in gains.values()) for i in range(len(addons))],
        "train_gain": pooled[:, train].mean(axis=1), "train_t": nw_t_rows(pooled[:, train]),
        "test_gain": pooled[:, test].mean(axis=1), "test_t": nw_t_rows(pooled[:, test]),
    })
    era_start = pidx[0]
    for era_name, end in ERAS:
        era = np.asarray((pidx >= era_start) & (pidx <= pd.Period(end, "Q")))
        out[f"gain_{era_name}"] = pooled[:, era].mean(axis=1)
        era_start = pd.Period(end, "Q") + 1
    for s, g in gains.items():
        out[f"gain_{s}"] = np.nanmean(g, axis=1)
        out[f"t_{s}"] = nw_t_rows(np.nan_to_num(g[:, ~np.isnan(g).all(axis=0)]))
    out = out.sort_values("pooled_t", ascending=False)

    # Walk-forward on the pooled gain.
    folds, wf = [], []
    t_end = pd.Period(WF_FIRST_TRAIN_END, "Q")
    while t_end + GAP_QUARTERS + 1 <= pidx[-1]:
        tr = np.asarray(pidx <= t_end)
        te = np.asarray((pidx > t_end + GAP_QUARTERS) & (pidx <= t_end + GAP_QUARTERS + WF_STEP))
        tt = nw_t_rows(pooled[:, tr])
        best = int(np.argmax(tt))
        use = tt[best] > NESTED_T
        g = pooled[best, te] if use else np.zeros(te.sum())
        folds.append({"fold": len(folds) + 1, "train": f"{pidx[0]}-{t_end}", "test": f"{pidx[te][0]}-{pidx[te][-1]}",
                      "addon": names[best] if use else "None (base models)", "train_t": tt[best],
                      "test_gain": g.mean()})
        wf += list(g)
        t_end += WF_STEP
    folds, wf = pd.DataFrame(folds), np.array(wf)
    wf_t = nw_t_rows(wf[None, :])[0] if np.abs(wf).sum() else np.nan

    tag = "_".join(g.lower() for g in ADDON_GROUPS) + f"_{ADDON_MODELS}"
    dest = Path(__file__).resolve().parent / f"pooled_addon_ic_{END_PERIOD}_{tag}"
    dest.mkdir(exist_ok=True)
    out.round(4).to_csv(dest / "pooled_summary.csv", index=False)
    folds.round(4).to_csv(dest / "pooled_wf_folds.csv", index=False)
    pd.DataFrame(notes).to_csv(dest / "pooled_models.csv", index=False)
    pd.DataFrame(pooled.T, index=pidx.astype(str), columns=names).assign(base_ic=base_pooled).round(4) \
        .to_csv(dest / "pooled_quarterly_gain.csv", index_label="period")

    pd.set_option("display.width", 260)
    print(f"\nPooled base IC (mean of {len(ics)} sectors): {base_pooled.mean():.3f}; {len(addons)} add-ons")
    print(out[["addon", "pooled_gain", "pooled_t", "pooled_t_adj", "pct_quarters_better", "sectors_better",
               "train_t", "test_gain", "test_t"]].round(3).to_string(index=False))
    print(folds.round(3).to_string(index=False))
    print(f"Walk-forward pooled gain {wf.mean():.4f}, t {wf_t:.2f}, folds with an add-on "
          f"{int((folds['addon'] != 'None (base models)').sum())}/{len(folds)}")
    print(f"\nWrote {dest.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()

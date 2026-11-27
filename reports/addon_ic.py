"""
Add-on test: can a Value or Momentum (or other) signal improve a candidate model?

Each of the report sector's models in models.JSON is held fixed in turn. Each
add-on is one more metric added to its score with weight w, on the same scale
as the model's own metric weights (1 = a full-weight metric, 0.5 = half):

    Score = sum(weight x bucket) over the model's metrics + w x add-on bucket

Add-ons are every ranked metric of the ADDON_GROUPS categories (default
Value,Momentum), as configured and reversed ("~"), alone or one metric of the
first group with one of the second (each at weight w), leaving out metrics of a
family the model already holds.

A model already at MAX_METRICS (half weights count as metrics) swaps instead of
adding: a single add-on replaces the model's lowest-weight metric (first of
ties), and pairs are skipped. The comparison is still against the full model.

Environment:
    REPORT_SECTOR="Energy"           sector (default Technology)
    ADDON_GROUPS=Sentiment,Momentum  metrics.JSON categories to draw add-ons from
    ADDON_MODELS=first               only the sector's #1 model in model_choices.JSON
                                     ("second" for #2, or letters, e.g. "A,C"; default all)

The question for each add-on is whether it beats the base model, so the key
statistic is the paired Newey-West t of the quarterly IC difference
(add-on model minus base), Bonferroni-adjusted for the number of add-on models
tried. Results are reported on the full sample, by era, on the holdout split,
and in walk-forward testing: each fold picks the add-on with the best training
paired t (none unless it exceeds combo_ic.NESTED_T) and scores it on the next
year.

Run from the project root:
    python reports/addon_ic.py
Writes CSVs to reports/<sector>_addon_ic_<end period>/ (git-ignored), each with
a "model" column naming the base model.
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

from combo_ic import (END_PERIOD, ERAS, GAP_QUARTERS, NESTED_T, SECTORS, TRAIN_END,  # noqa: E402
                      WF_FIRST_TRAIN_END, WF_STEP, bonferroni_t, nw_t_rows, spearman_rows)
from factor_ic import SECTOR_SLUG, nw_t  # noqa: E402
from metrics_cfg import load_metrics_cfg  # noqa: E402
from models_cfg import Model, bucket as model_bucket, label, sector_models  # noqa: E402
from panel_prep import PanelPrep  # noqa: E402

ADDON_GROUPS = tuple(g.strip() for g in os.environ.get("ADDON_GROUPS", "Value,Momentum").split(",") if g.strip())
ADDON_MODELS = os.environ.get("ADDON_MODELS", "").strip()
MAX_METRICS = 5  # the user's cap on metrics per model (half-weight metrics count)
WEIGHTS = (1.0, 0.5)
TOP_QUARTERLY = 5  # add-on models per base model whose quarterly IC is written out


def main() -> None:
    models = sector_models(SECTORS[0])
    if not models:
        sys.exit(f"No models for {SECTORS[0]} in models.JSON.")
    if ADDON_MODELS:
        if ADDON_MODELS.lower() in ("first", "second"):
            choices = json.loads((ROOT / "model_choices.JSON").read_text(encoding="utf-8"))
            keep = [choices[SECTORS[0]][ADDON_MODELS.capitalize()]]
        else:
            keep = [x.strip() for x in ADDON_MODELS.split(",") if x.strip()]
        models = {k: models[k] for k in keep}
    prep = PanelPrep(sectors=SECTORS, end_period=END_PERIOD)
    d = prep.prepare()
    y_col = f"{prep.target.removesuffix('.Y')}.R.Y"
    cfg = load_metrics_cfg()["Metrics"]
    standardize = prep.standardize_map()
    family_of = prep.family_map()
    n = prep.n_buckets

    def bucket(m: str) -> np.ndarray:
        """Rank bucket of m; "~m" flips actual ranks only (filled ranks keep their value)."""
        if m.startswith("~"):
            r = d[f"{m[1:]}.R"]
            return r.where(d[f"{m[1:]}.F"].eq(1), n + 1 - r).to_numpy(float)
        return d[f"{m}.R"].to_numpy(float)

    period = d.index.get_level_values("Period")
    periods = sorted(period.unique())
    pidx = pd.PeriodIndex(periods)
    y = d[y_col].to_numpy(float)
    train_end = pd.Period(TRAIN_END, "Q")
    train = np.asarray(pidx <= train_end)
    test = np.asarray(pidx > train_end + GAP_QUARTERS)
    all_addons = {grp: [x for m in cfg[grp] if standardize.get(m) != "None" for x in (m, f"~{m}")] for grp in ADDON_GROUPS}
    cache = {m: bucket(m) for grp in ADDON_GROUPS for m in all_addons[grp]}

    summaries, bases, all_folds, wf_summaries, quarterlies = [], [], [], [], []
    for name, model in models.items():
        out, base_row, folds, wf_summary, quarterly = test_model(
            name, model, d, n, y, period, periods, pidx, train, test, all_addons, cache, family_of)
        summaries.append(out); bases.append(base_row); all_folds.append(folds)
        wf_summaries.append(wf_summary); quarterlies.append(quarterly)

    suffix = "" if ADDON_GROUPS == ("Value", "Momentum") else "_" + "_".join(g.lower() for g in ADDON_GROUPS)
    suffix += f"_{ADDON_MODELS.lower().replace(',', '')}" if ADDON_MODELS else ""
    dest = Path(__file__).resolve().parent / f"{SECTOR_SLUG}_addon_ic_{END_PERIOD}{suffix}"
    dest.mkdir(exist_ok=True)
    pd.concat(summaries).round(4).to_csv(dest / "addon_summary.csv", index=False)
    pd.DataFrame(bases).round(4).to_csv(dest / "addon_base.csv", index=False)
    pd.concat(all_folds).round(4).to_csv(dest / "addon_wf_folds.csv", index=False)
    pd.concat(wf_summaries).round(4).to_csv(dest / "addon_wf_summary.csv", index=False)
    pd.concat(quarterlies).round(4).to_csv(dest / "addon_quarterly.csv", index=False)
    print(f"\nWrote {dest.relative_to(ROOT)}/")


def test_model(name: str, model: Model, d, n, y, period, periods, pidx, train, test, all_addons, cache, family_of):
    parts = [v.weight * model_bucket(d, v, n).to_numpy(float) for v in model]
    base = sum(parts)
    held = {v.family for v in model}
    addons = {grp: [m for m in ms if family_of.get(m.lstrip("~")) not in held] for grp, ms in all_addons.items()}
    sets = [(a,) for grp in ADDON_GROUPS for a in addons[grp]]
    if len(ADDON_GROUPS) == 2:
        g1, g2 = ADDON_GROUPS
        sets += [(a, b) for a in addons[g1] for b in addons[g2]]
    # At the cap, a single add-on swaps out the lowest-weight metric; pairs would need two swaps.
    drop = None
    if len(model) >= MAX_METRICS:
        drop = min(range(len(model)), key=lambda i: model[i].weight)
        sets = [s for s in sets if len(s) == 1]
        print(f"{name} has {len(model)} metrics: each add-on replaces {model[drop].key}")
    start = base if drop is None else base - parts[drop]
    models = [(s, w) for s in sets for w in WEIGHTS]
    scores = np.stack([base] + [start + w * sum(cache[m] for m in s) for s, w in models])

    ic = np.empty((len(scores), len(periods)))
    for j, p in enumerate(periods):
        rows = np.flatnonzero(period == p)
        ic[:, j] = spearman_rows(scores[:, rows], y[rows])
    assert not np.isnan(ic).any(), "a quarter's IC is undefined"
    diff = ic[1:] - ic[0]

    out = pd.DataFrame({
        "model": name,
        "addon": [" + ".join(s) for s, _ in models],
        "replaces": "" if drop is None else model[drop].key,
        "kind": [" + ".join(ADDON_GROUPS) if len(s) == 2 else next(g for g in ADDON_GROUPS if s[0] in addons[g])
                 for s, _ in models],
        "weight": [w for _, w in models],
        "full_ic": ic[1:].mean(axis=1),
        "full_t": nw_t_rows(ic[1:]),
        "gain": diff.mean(axis=1),
        "gain_t": nw_t_rows(diff),
        "gain_t_adj": bonferroni_t(nw_t_rows(diff), len(models)),
        "pct_quarters_better": (diff > 0).mean(axis=1),
        "train_gain": diff[:, train].mean(axis=1),
        "train_gain_t": nw_t_rows(diff[:, train]),
        "test_gain": diff[:, test].mean(axis=1),
        "test_gain_t": nw_t_rows(diff[:, test]),
        "test_ic": ic[1:, test].mean(axis=1),
        "worst_4q_ic": pd.DataFrame(ic[1:]).T.rolling(4).mean().min().to_numpy(),
    })
    era_start = pidx[0]
    for era_name, end in ERAS:
        era = np.asarray((pidx >= era_start) & (pidx <= pd.Period(end, "Q")))
        out[f"gain_{era_name}"] = diff[:, era].mean(axis=1)
        era_start = pd.Period(end, "Q") + 1
    out = out.sort_values("gain_t", ascending=False)

    base_row = {
        "model": name, "metrics": label(model), "full_ic": ic[0].mean(), "full_t": nw_t(pd.Series(ic[0])),
        "test_ic": ic[0, test].mean(), "worst_4q_ic": pd.Series(ic[0]).rolling(4).mean().min(),
        "addon_models": len(models),
    }
    era_start = pidx[0]
    for era_name, end in ERAS:
        era = np.asarray((pidx >= era_start) & (pidx <= pd.Period(end, "Q")))
        base_row[f"ic_{era_name}"] = ic[0, era].mean()
        era_start = pd.Period(end, "Q") + 1

    # Walk-forward: each fold keeps the add-on with the best training paired t, if above NESTED_T.
    folds, wf_rows = [], []
    t_end = pd.Period(WF_FIRST_TRAIN_END, "Q")
    while t_end + GAP_QUARTERS + 1 <= pidx[-1]:
        tr = np.asarray(pidx <= t_end)
        te = np.asarray((pidx > t_end + GAP_QUARTERS) & (pidx <= t_end + GAP_QUARTERS + WF_STEP))
        t = nw_t_rows(diff[:, tr])
        best = int(np.argmax(t))
        use = t[best] > NESTED_T
        pick = 1 + best if use else 0
        folds.append({"model": name, "fold": len(folds) + 1, "train": f"{pidx[0]}-{t_end}",
                      "test": f"{pidx[te][0]}-{pidx[te][-1]}",
                      "addon": out_label(models[best]) if use else "None (base model)",
                      "train_gain_t": t[best], "test_ic_base": ic[0, te].mean(), "test_ic_pick": ic[pick, te].mean()})
        wf_rows += [{"period": str(pidx[j]), "fold": len(folds), "ic_base": ic[0, j], "ic_pick": ic[pick, j]}
                    for j in np.flatnonzero(te)]
        t_end += WF_STEP
    folds, wf_q = pd.DataFrame(folds), pd.DataFrame(wf_rows)
    gain = wf_q["ic_pick"] - wf_q["ic_base"]
    wf_summary = pd.DataFrame([{
        "model": name, "folds": len(folds), "folds_with_addon": int((folds["addon"] != "None (base model)").sum()),
        "wf_ic_base": wf_q["ic_base"].mean(), "wf_ic_pick": wf_q["ic_pick"].mean(),
        "wf_gain": gain.mean(), "wf_gain_t": nw_t(gain) if gain.abs().sum() else np.nan,
    }])

    # Quarterly IC of the base model and its leading add-ons, one row per model, series and quarter.
    series = [("Base model", ic[0])] + [(f"{out.at[i, 'addon']} (w={out.at[i, 'weight']:g})", ic[1 + i])
                                        for i in out.head(TOP_QUARTERLY).index]
    quarterly = pd.DataFrame([{"model": name, "series": s, "period": str(p), "ic": v[j]}
                              for s, v in series for j, p in enumerate(periods)])

    pd.set_option("display.width", 240)
    pd.set_option("display.max_colwidth", 50)
    print(f"\n== Base model {name}: {label(model)}")
    print(pd.DataFrame([base_row]).drop(columns=["model", "metrics"]).round(3).to_string(index=False))
    print(f"Top 10 of {len(models)} add-on models by paired t of the IC gain:")
    print(out.head(10).drop(columns=["model", "train_gain", "test_gain_t"]).round(3).to_string(index=False))
    print(wf_summary.drop(columns="model").round(3).to_string(index=False))
    return out, base_row, folds, wf_summary, quarterly


def out_label(model) -> str:
    s, w = model
    return " + ".join(s) + f" (w={w:g})"


if __name__ == "__main__":
    main()

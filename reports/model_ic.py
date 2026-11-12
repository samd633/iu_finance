"""
Candidate-model results: the IC of each of the report sector's models in models.JSON.

Each model's score is its weighted average bucket (models_cfg.score); its IC is
the quarterly Spearman correlation of the score with the forward-return bucket,
as in combo_ic. Reported per model: full-sample IC and Newey-West t, the share of
quarters with IC > 0, the worst paired t against each model with one metric
left out (the nested rule; weights of the rest unchanged), the holdout split
(training to TRAIN_END, test after the GAP_QUARTERS gap), IC by era and the
worst four-quarter average IC. Also each metric's own IC in the direction the
model uses it, and how alike the models are.

The models were chosen after looking at these same quarters, so these are
in-sample results; the holdout and walk-forward tests of the searches that found
them (combo_ic, beam_ic) are the out-of-sample evidence.

Run from the project root (REPORT_SECTOR picks the sector, as for the other reports):
    python reports/model_ic.py
Writes reports/<sector>_model_ic_<end period>/ (git-ignored):
    model_summary.csv    one row per model
    model_metrics.csv    one row per model metric: weight, direction used, own IC and t
    model_quarterly.csv  each model's IC by quarter
    model_corr.csv       each pair of models: average per-quarter Spearman correlation
                         of their scores, and correlation of their quarterly ICs
    model_formulas.csv   metrics.JSON definition of each metric the models use
    model_fields.csv     each field those formulas use, down to the FMP inputs
"""
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from combo_ic import END_PERIOD, ERAS, GAP_QUARTERS, TRAIN_END, nw_t_rows, spearman_rows  # noqa: E402
from factor_ic import SECTOR_SLUG, SECTORS  # noqa: E402
from metrics_cfg import load_metrics_cfg  # noqa: E402
from models_cfg import Var, label, score, sector_models  # noqa: E402
from panel_prep import PanelPrep  # noqa: E402


def main() -> None:
    models = sector_models(SECTORS[0])
    if not models:
        sys.exit(f"No models for {SECTORS[0]} in models.JSON.")
    prep = PanelPrep(sectors=SECTORS, end_period=END_PERIOD)
    d = prep.prepare()
    y = d[f"{prep.target.removesuffix('.Y')}.R.Y"].to_numpy(float)
    period = d.index.get_level_values("Period")
    periods = sorted(period.unique())
    pidx = pd.PeriodIndex(periods)
    rows_of = [np.flatnonzero(period == p) for p in periods]

    def qic(s: np.ndarray) -> np.ndarray:
        """Quarterly IC of each column of s (a flat score in a quarter counts as IC 0)."""
        ic = np.column_stack([spearman_rows(s[r].T, y[r]) for r in rows_of])
        ic[np.column_stack([np.ptp(s[r], axis=0) == 0 for r in rows_of])] = 0.0
        return np.nan_to_num(ic)

    def model_ic(m: list[Var]) -> np.ndarray:
        return qic(score(d, m, prep.n_buckets).to_numpy(float)[:, None])[0]

    train = np.asarray(pidx <= pd.Period(TRAIN_END, "Q"))
    test = np.asarray(pidx > pd.Period(TRAIN_END, "Q") + GAP_QUARTERS)
    eras, era_start = {}, pidx[0]
    for name, end in ERAS:
        eras[name] = np.asarray((pidx >= era_start) & (pidx <= pd.Period(end, "Q")))
        era_start = pd.Period(end, "Q") + 1

    summary, metrics, quarterly, ics = [], [], [], {}
    for name, m in models.items():
        ic = ics[name] = model_ic(m)
        subs = [model_ic(m[:i] + m[i + 1:]) for i in range(len(m))] if len(m) > 1 else []
        row = {"model": name, "metrics": label(m), "n_metrics": len(m),
               "sample": f"{periods[0]}-{periods[-1]}", "quarters": len(periods),
               "train": f"{periods[0]}-{TRAIN_END}", "test": f"{pidx[test][0]}-{pidx[test][-1]}",
               "full_ic": ic.mean(), "full_t": nw_t_rows(ic[None])[0], "full_pct_pos": (ic > 0).mean(),
               "full_sub_t": nw_t_rows(np.vstack([ic - s for s in subs])).min() if subs else np.nan,
               "train_ic": ic[train].mean(), "train_t": nw_t_rows(ic[None, train])[0],
               "test_ic": ic[test].mean(), "test_t": nw_t_rows(ic[None, test])[0], "test_pct_pos": (ic[test] > 0).mean()}
        row.update({f"ic_{e}": ic[msk].mean() for e, msk in eras.items()})
        row["worst_4q_ic"] = pd.Series(ic).rolling(4).mean().min()
        summary.append(row)
        for i, v in enumerate(m, 1):
            own = model_ic([Var(v.name, 1.0, v.reversed, v.category, v.family)])
            metrics.append({"model": name, "position": i, "metric": v.name, "reversed": "Yes" if v.reversed else "No",
                            "weight": v.weight, "category": v.category, "family": v.family,
                            "direction_used": prep.direction_map()[v.name] if not v.reversed
                            else {"Higher": "Lower", "Lower": "Higher"}[prep.direction_map()[v.name]],
                            "own_ic": own.mean(), "own_t": nw_t_rows(own[None])[0]})
        quarterly += [{"model": name, "period": str(p), "ic": ic[j]} for j, p in enumerate(periods)]

    scores = {name: score(d, m, prep.n_buckets) for name, m in models.items()}
    corr = []
    for a, b in combinations(models, 2):
        per_q = [scores[a].iloc[r].corr(scores[b].iloc[r], method="spearman") for r in rows_of]
        corr.append({"model_a": a, "model_b": b, "score_corr": np.nanmean(per_q),
                     "ic_corr": np.corrcoef(ics[a], ics[b])[0, 1]})

    formulas, fields = formula_tables(models)

    dest = Path(__file__).resolve().parent / f"{SECTOR_SLUG}_model_ic_{END_PERIOD}"
    dest.mkdir(exist_ok=True)
    formulas.to_csv(dest / "model_formulas.csv", index=False)
    fields.to_csv(dest / "model_fields.csv", index=False)
    summary, metrics, quarterly, corr = (pd.DataFrame(x) for x in (summary, metrics, quarterly, corr))
    summary.round(4).to_csv(dest / "model_summary.csv", index=False)
    metrics.round(4).to_csv(dest / "model_metrics.csv", index=False)
    quarterly.round(4).to_csv(dest / "model_quarterly.csv", index=False)
    corr.round(4).to_csv(dest / "model_corr.csv", index=False)

    pd.set_option("display.width", 240)
    pd.set_option("display.max_colwidth", 90)
    print(f"{SECTORS[0]}: {periods[0]}-{periods[-1]}, {len(periods)} quarters")
    print(summary.drop(columns="metrics").round(3).to_string(index=False))
    print(summary[["model", "metrics"]].to_string(index=False))
    print(corr.round(3).to_string(index=False))
    print(f"\nWrote {dest.relative_to(ROOT)}/")


def formula_tables(models: dict[str, list[Var]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """metrics.JSON definitions of every metric the models use, and of every field those
    formulas reach (followed through field formulas down to the FMP inputs)."""
    cfg = load_metrics_cfg()
    defs = {name: m for group in cfg["Metrics"].values() for name, m in group.items()}
    field_cfg = cfg["Fields"]
    token = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")

    used: dict[str, list[str]] = {}
    for name, model in models.items():
        for v in model:
            used.setdefault(v.name, []).append(name + (" (reversed)" if v.reversed else ""))
    rows, todo = [], []
    for metric, in_models in used.items():
        m = defs[metric]
        rows.append({"metric": metric, "models": ", ".join(in_models), "description": m.get("Description", ""),
                     "formula": m["Formula"], "ranked_within": m["Standardize"], "direction": m["Direction"],
                     "bottom_if": m.get("Bottom_If", ""), "family": m.get("Family", "")})
        todo += [t for t in token.findall(m["Formula"] + " " + m.get("Bottom_If", "")) if t in field_cfg]
    seen, frows = set(), []
    while todo:
        f = todo.pop(0)
        if f in seen:
            continue
        seen.add(f)
        fc = field_cfg[f]
        computed = fc["Source"] == "Formula"
        if computed:
            definition = fc["Formula"]
        else:
            where = {"IS": "income statement", "CF": "cash-flow statement", "BS": "balance sheet"}.get(fc["Source"])
            scale = {"/ 1_000_000": ", in millions", "/ -1_000_000": ", in millions, sign flipped"}.get(fc.get("Formula"), "")
            definition = (f"FMP {where} field {fc['API']}{scale}" if where
                          else "FMP daily close price" if fc["Source"] == "QuarterEndPrice"
                          else f"FMP {fc['Source']} ({fc['API']})")
        frows.append({"field": f, "description": fc.get("Description", ""), "definition": definition,
                      "kind": "computed" if computed else "FMP input"})
        if computed:
            todo += [t for t in token.findall(fc["Formula"]) if t in field_cfg and t not in seen]
    return pd.DataFrame(rows), pd.DataFrame(frows)


if __name__ == "__main__":
    main()

"""
Beam search for multi-metric models: which combinations of ranked metrics
(".R") from the categories in SEARCH_CATEGORIES (Quality, Growth, Value and
Sentiment; Momentum is left out until candidate models are settled) best line
up with the ranked 1-year forward return (".R.Y") in PanelPrep's panel.

A model's score is the average of its metrics' buckets, each metric weighted
equally whatever its category (1 = best). Its IC is the Spearman correlation
between that score and the forward-return bucket each quarter, as in
factor_ic.py. With BEAM_HALF_WEIGHT=1 each metric is also tried at weight 1/2
(relative to the others); only relative weights matter, so a model whose
metrics are all at 1/2 is the same as all at 1.

Search, on any window:
  1. Every pair of metrics is scored; the top BEAM_WIDTH pairs are kept.
  2. Each kept model is grown by every metric it could add; the top
     BEAM_WIDTH of the kept models plus the grown ones are kept (2 or 3
     metrics).
  3. Repeated until MAX_SIZE metrics (top BEAM_WIDTH of 2, 3 or 4 metrics
     with MAX_SIZE = 4).
Rules, at every step:
  - At most one metric per family (metrics.JSON "Family").
  - Ranked by the window's Newey-West t-stat of the quarterly IC.
  - Nested rule: a model must beat every model one metric smaller that it
    contains (a pair: each of its two metrics alone) by a paired Newey-West t
    of the quarterly IC difference above NESTED_T.
  - The kept models hold at most one model per set of families, so they are
    BEAM_WIDTH different ideas rather than variants of one (runner-up variants
    are reported separately).
Families in FLIP_FAMILIES (investment, leverage, and short- and long-term
momentum, which can predict in either direction depending on the sector or
horizon: trend-following vs reversal) are also tried flipped ("~"
prefix, same family): actual ranks reversed, filled ranks (middle, or bottom
under Bottom_If) left as filled.

Three uses of that search (split, gap and folds from common.py):
  - Holdout: search on TRAIN_END and earlier, report the later test window.
  - Walk-forward: the whole search is rerun on everything up to each
    year-end from WF_FIRST_TRAIN_END and the best model after each step is
    scored on the next WF_STEP quarters after the gap. Strung together, those
    out-of-sample ICs show whether later steps (bigger models) help. Also run
    with each NESTED_T_ALTERNATIVES threshold (None = no nested rule), and
    against the best single metric picked the same way.
  - Final: search on the full sample.
Raw t-stats are also shown Bonferroni-adjusted for the number of models the
search scored.

Run from the project root:
    python reports/beam_ic.py
for Technology; set REPORT_SECTOR for another sector and BEAM_HALF_WEIGHT=1
for the 1/2-weight variant (PowerShell: $env:BEAM_HALF_WEIGHT = "1").
BEAM_EXCLUDE_FAMILIES=Leverage (comma-separated) leaves those families out.
BEAM_EXCLUDE_METRICS=ROIC,Asset_G_Rate leaves those metrics out with their
horizon versions (ROIC_3Yr, ROIC_5Yr, ...); the rest of their families stays.
BEAM_REQUIRE_FAMILIES=Payout keeps only models holding a metric from one of
those families (suffix ".._req_<family>"). BEAM_MAX_SIZE=4 caps models at 4
metrics (default 5; suffix ".._max<k>").
BEAM_EXCLUDE_TAG=fin_fit names the output folder ".._fin_fit" in place of the "_no_.." list.
BEAM_FLIP_FAMILIES=Return_on_Capital also tries those families flipped ("~"; suffix ".._flip_<family>").
BEAM_MIN_SINGLE_T=0.5 screens out options whose own NW t on the search's
window (full sample, holdout training, each fold's training) is below 0.5, in
the direction the option ranks; either direction of a flipped family can pass.
Writes CSVs to reports/<sector>_beam_ic_<end period>/ (".._half" for the
1/2-weight variant, ".._no_<family>" per excluded family or metric, ".._min_t<cutoff>"
for the screen; CSV files are
git-ignored; rerun to regenerate them).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (END_PERIOD, ERAS, GAP_QUARTERS, NESTED_T, NESTED_T_ALTERNATIVES, SECTOR_SLUG,  # noqa: E402
                    SECTORS, TRAIN_END, WF_FIRST_TRAIN_END, WF_STEP, bonferroni_t, nw_t, nw_t_rows,
                    spearman_rows)
from metrics_cfg import load_metrics_cfg  # noqa: E402
from models_cfg import label as model_label, sector_models  # noqa: E402
from panel_prep import PanelPrep  # noqa: E402

BEAM_WIDTH = 5
MAX_SIZE_DEFAULT = 5
MAX_SIZE = int(os.environ.get("BEAM_MAX_SIZE", MAX_SIZE_DEFAULT))  # e.g. BEAM_MAX_SIZE=4 stops after step 4
FLIP_FAMILIES_DEFAULT = ("Investment", "Leverage", "RD_Intensity", "ST_Momentum", "LT_Momentum")
# Extra families tried flipped too, e.g. BEAM_FLIP_FAMILIES=Return_on_Capital,EPS_Growth (comma-separated;
# suffix ".._flip_<family>"), for a sector where they reliably predict the opposite way.
EXTRA_FLIP_FAMILIES = tuple(f.strip() for f in os.environ.get("BEAM_FLIP_FAMILIES", "").split(",")
                            if f.strip() and f.strip() not in FLIP_FAMILIES_DEFAULT)
FLIP_FAMILIES = FLIP_FAMILIES_DEFAULT + EXTRA_FLIP_FAMILIES
HALF_WEIGHT = os.environ.get("BEAM_HALF_WEIGHT", "0") == "1"
WEIGHTS = (1.0, 0.5) if HALF_WEIGHT else (1.0,)
# Families left out of the search, e.g. BEAM_EXCLUDE_FAMILIES=Leverage (comma-separated).
EXCLUDE_FAMILIES = tuple(f.strip() for f in os.environ.get("BEAM_EXCLUDE_FAMILIES", "").split(",") if f.strip())
# Metrics left out of the search, e.g. BEAM_EXCLUDE_METRICS=ROIC,Asset_G_Rate (comma-separated): each name
# also drops its horizon versions (ROIC -> ROIC_3Yr, ROIC_5Yr) and flipped versions; the rest of the family stays.
EXCLUDE_METRICS = tuple(m.strip() for m in os.environ.get("BEAM_EXCLUDE_METRICS", "").split(",") if m.strip())
# Folder tag in place of the "_no_<family>" list when that list is long, e.g. BEAM_EXCLUDE_TAG=fin_fit.
EXCLUDE_TAG = os.environ.get("BEAM_EXCLUDE_TAG", "").strip()
# Families a model must draw on, e.g. BEAM_REQUIRE_FAMILIES=Payout: every model searched holds at least one
# metric from one of them (the starting pairs must, and growing a model keeps it).
REQUIRE_FAMILIES = tuple(f.strip() for f in os.environ.get("BEAM_REQUIRE_FAMILIES", "").split(",") if f.strip())
# Single-metric screen, e.g. BEAM_MIN_SINGLE_T=0.5: a search only uses options whose own NW t on
# that search's window (full sample, holdout training, or each walk-forward fold's training) is
# at least this, in the direction the option ranks (a flipped option is judged on its own t, so
# either direction of a flipped family can pass). Unset = no screen.
_min_t = os.environ.get("BEAM_MIN_SINGLE_T", "").strip()
MIN_SINGLE_T = float(_min_t) if _min_t else None
RUNNER_UPS = 3            # variants of each final model's families reported
CATEGORIES = ("Quality", "Growth", "Value", "Sentiment", "Momentum")
# Categories the search draws metrics from. Momentum is left out for now: it is to be
# tested on top of the candidate models once those are chosen.
SEARCH_CATEGORIES = ("Quality", "Growth", "Value", "Sentiment")
BATCH = 2_000             # models scored at once (memory: rows x BATCH floats)


def excluded_metric(m: str) -> bool:
    """True for a metric left out by BEAM_EXCLUDE_METRICS (the name itself or one of its horizon versions)."""
    return any(m == x or m.startswith(f"{x}_") for x in EXCLUDE_METRICS)


def canonical(members) -> tuple:
    """A model as a sorted tuple of (option index, weight); all-1/2 becomes all-1 (same ranks)."""
    members = tuple(sorted(members))
    if members and all(w == 0.5 for _, w in members):
        members = tuple((o, 1.0) for o, _ in members)
    return members


def main() -> None:
    prep = PanelPrep(sectors=SECTORS, end_period=END_PERIOD)
    d = prep.prepare()
    y_col = f"{prep.target.removesuffix('.Y')}.R.Y"
    cfg = load_metrics_cfg()["Metrics"]
    directions, families = prep.direction_map(), prep.family_map()

    # Options: every ranked metric as configured, plus flipped versions in FLIP_FAMILIES.
    names, fam, cat, cols = [], [], [], []
    for g in SEARCH_CATEGORIES:
        for m in cfg[g]:
            if m not in families or families[m] in EXCLUDE_FAMILIES or excluded_metric(m):
                continue
            if d[f"{m}.F"].eq(1).all():
                continue  # no values in this sector (e.g. the bank metrics, limited to Financials)
            names.append(m), fam.append(families[m]), cat.append(g), cols.append(d[f"{m}.R"])
            if families[m] in FLIP_FAMILIES:
                flipped = d[f"{m}.R"].where(d[f"{m}.F"].eq(1), prep.n_buckets + 1 - d[f"{m}.R"])
                names.append(f"~{m}"), fam.append(families[m]), cat.append(g), cols.append(flipped)
    b = np.column_stack([c.to_numpy(float) for c in cols])
    assert not np.isnan(b).any(), "a filled rank is missing"
    n_opt = len(names)

    period = d.index.get_level_values("Period")
    periods = sorted(period.unique())
    rows_of = [np.flatnonzero(period == p) for p in periods]
    y = d[y_col].to_numpy(float)
    pidx = pd.PeriodIndex(periods)

    # Quarterly IC of every model scored, keyed by canonical model (window-independent, so shared by all searches).
    ic_cache: dict[tuple, np.ndarray] = {}

    def ensure(models) -> None:
        todo = [m for m in dict.fromkeys(models) if m not in ic_cache]
        for k in range(0, len(todo), BATCH):
            chunk = todo[k:k + BATCH]
            w = np.zeros((n_opt, len(chunk)))
            for j, m in enumerate(chunk):
                for o, wt in m:
                    w[o, j] = wt
            scores = b @ w  # rows x models; lower = better, like the buckets
            ic = np.column_stack([spearman_rows(scores[r].T, y[r]) for r in rows_of])
            # A score with no spread in a quarter (every company in the middle bucket,
            # e.g. Net_Upgrades before FMP's grades history starts in 2012) carries no
            # information that quarter: its IC is undefined, so count it as 0.
            flat = np.column_stack([np.ptp(scores[r], axis=0) == 0 for r in rows_of])
            assert not np.isnan(ic[~flat]).any(), "a quarter's IC is undefined"
            ic[flat] = 0.0
            ic_cache.update(zip(chunk, ic))

    def families_of(m: tuple) -> frozenset:
        return frozenset(fam[o] for o, _ in m)

    def subs_of(m: tuple) -> list[tuple]:
        return [canonical(m[:i] + m[i + 1:]) for i in range(len(m))]

    def label(m: tuple) -> str:
        order = sorted(m, key=lambda ow: (CATEGORIES.index(cat[ow[0]]), ow[0]))
        return " + ".join(names[o] + ("(1/2)" if w == 0.5 else "") for o, w in order)

    def grow(m: tuple) -> list[tuple]:
        used = families_of(m)
        return [canonical(m + ((o, w),)) for o in range(n_opt) if fam[o] not in used for w in WEIGHTS]

    singles = [((o, 1.0),) for o in range(n_opt)]
    pairs = list(dict.fromkeys(canonical(((a, wa), (c, wc))) for a in range(n_opt) for c in range(a + 1, n_opt)
                               if fam[a] != fam[c] and (not REQUIRE_FAMILIES or {fam[a], fam[c]} & set(REQUIRE_FAMILIES))
                               for wa in WEIGHTS for wc in WEIGHTS))
    ensure(singles + pairs)

    def screen(window: np.ndarray) -> np.ndarray:
        """Options the search may use on `window` (all of them without MIN_SINGLE_T)."""
        if MIN_SINGLE_T is None:
            return np.ones(n_opt, bool)
        return nw_t_rows(np.stack([ic_cache[s][window] for s in singles])) >= MIN_SINGLE_T

    def search(window: np.ndarray, thr: float):
        """Beam search on `window`. Returns (kept models after each step, {model: (t, min_sub_t, eligible)})."""
        seen: dict[tuple, tuple] = {}
        allowed = screen(window)

        def usable(m: tuple) -> bool:
            return all(allowed[o] for o, _ in m)

        def score(cands: list[tuple]) -> None:
            cands = [c for c in dict.fromkeys(cands) if c not in seen]
            if not cands:
                return
            ensure(cands + [s for c in cands for s in subs_of(c)])
            t = nw_t_rows(np.stack([ic_cache[c][window] for c in cands]))
            parent = [i for i, c in enumerate(cands) for _ in c]
            diff = np.stack([ic_cache[c][window] - ic_cache[s][window] for c in cands for s in subs_of(c)])
            sub_t = np.full(len(cands), np.inf)
            np.minimum.at(sub_t, parent, nw_t_rows(diff))
            for c, ti, si in zip(cands, t, sub_t):
                seen[c] = (ti, si, si > thr)

        def keep(pool: list[tuple]) -> list[tuple]:
            kept, ideas = [], set()
            for c in sorted((c for c in dict.fromkeys(pool) if seen[c][2]), key=lambda c: -seen[c][0]):
                if families_of(c) not in ideas:
                    kept.append(c)
                    ideas.add(families_of(c))
                    if len(kept) == BEAM_WIDTH:
                        break
            return kept

        start = [p for p in pairs if usable(p)]
        score(start)
        beam = keep(start)
        history = [beam]
        for _ in range(3, MAX_SIZE + 1):
            grown = [g for m in beam for g in grow(m) if usable(g)]
            score(grown)
            beam = keep(beam + grown)
            history.append(beam)
        return history, seen

    def ic_of(m, window):
        return ic_cache[m][window]

    train_end = pd.Period(TRAIN_END, "Q")
    train = np.asarray(pidx <= train_end)
    test = np.asarray(pidx > train_end + GAP_QUARTERS)
    full = np.ones(len(periods), bool)
    steps = [f"step {k} (up to {k} metrics)" for k in range(2, MAX_SIZE + 1)]

    def describe(m, seen, window_name, window, n_scored):
        t, sub_t, _ = seen[m]
        return {"model": label(m), "n_metrics": len(m),
                "categories": " + ".join(sorted({cat[o] for o, _ in m}, key=CATEGORIES.index)),
                "families": " + ".join(sorted(families_of(m))),
                f"{window_name}_ic": ic_of(m, window).mean(), f"{window_name}_t": t,
                f"{window_name}_t_adj": bonferroni_t(np.array([t]), np.array([n_scored]))[0],
                "min_sub_t": sub_t, f"{window_name}_pct_pos": (ic_of(m, window) > 0).mean()}

    # Final: search on the full sample.
    full_hist, full_seen = search(full, NESTED_T)
    n_full = len(full_seen)
    beam_steps = pd.DataFrame([{"step": steps[s], "rank": r + 1, **describe(m, full_seen, "full", full, n_full)}
                               for s, beam in enumerate(full_hist) for r, m in enumerate(beam)])
    final = pd.DataFrame([{"rank": r + 1, **describe(m, full_seen, "full", full, n_full)}
                          for r, m in enumerate(full_hist[-1])])
    eras, era_start = [], pidx[0]
    for name, end in ERAS:
        eras.append((name, np.asarray((pidx >= era_start) & (pidx <= pd.Period(end, "Q")))))
        era_start = pd.Period(end, "Q") + 1
    for name, era in eras:
        final[f"ic_{name}"] = [ic_of(m, era).mean() for m in full_hist[-1]]
    final["worst_4q_ic"] = [pd.Series(ic_cache[m]).rolling(4).mean().min() for m in full_hist[-1]]

    def window_stats(m) -> dict:
        ic = ic_cache[m]
        return {"full_ic": ic.mean(), "full_t": nw_t(pd.Series(ic)), "full_pct_pos": (ic > 0).mean(),
                "train_ic": ic[train].mean(), "train_t": nw_t(pd.Series(ic[train])),
                "test_ic": ic[test].mean(), "test_t": nw_t(pd.Series(ic[test])),
                **{f"ic_{name}": ic[era].mean() for name, era in eras}}

    # Every option on its own (flipped versions included), with its family and category.
    singles_tbl = pd.DataFrame([{"metric": names[o], "category": cat[o], "family": fam[o],
                                 "direction": ("flipped " if names[o].startswith("~") else "")
                                 + directions[names[o].lstrip("~")],
                                 **window_stats(s)} for o, s in enumerate(singles)])
    if MIN_SINGLE_T is not None:
        singles_tbl["passes_screen_full"] = screen(full)
        singles_tbl["passes_screen_train"] = screen(train)

    # The sector's models in models.JSON (weighted as stored), and the same metrics at equal weight.
    # A model using a metric that isn't an option of this search (e.g. an excluded family) is skipped.
    chosen_rows, chosen_q = [], []
    for name, vars_ in sector_models(SECTORS[0]).items():
        if any(v.key not in names for v in vars_):
            print(f"Model {name} ({model_label(vars_)}) uses a metric outside this search; not compared.")
            continue
        for weighting, model in [("as in models.JSON", tuple((names.index(v.key), v.weight) for v in vars_)),
                                 ("equal weight", tuple((names.index(v.key), 1.0) for v in vars_))]:
            ensure([model])
            role = f"Model {name}"
            chosen_rows.append({"role": role, "weighting": weighting, "model": model_label(vars_), "n_metrics": len(model),
                                **window_stats(model)})
            chosen_q += [{"period": str(p), "role": role, "weighting": weighting, "ic": ic_cache[model][j]}
                         for j, p in enumerate(periods)]
    chosen_tbl, chosen_q = pd.DataFrame(chosen_rows), pd.DataFrame(chosen_q)
    final_q = pd.DataFrame([{"period": str(p), "rank": r + 1, "model": label(m), "ic": ic_cache[m][j]}
                            for r, m in enumerate(full_hist[-1]) for j, p in enumerate(periods)])

    # Runner-up variants: other eligible models scored in the full search with the same families.
    runner = []
    for r, m in enumerate(full_hist[-1]):
        same = sorted((c for c, v in full_seen.items() if v[2] and c != m and families_of(c) == families_of(m)),
                      key=lambda c: -full_seen[c][0])
        for k, c in enumerate(same[:RUNNER_UPS]):
            runner.append({"final_rank": r + 1, "final_model": label(m), "variant": k + 1, "model": label(c),
                           "full_ic": ic_of(c, full).mean(), "full_t": full_seen[c][0]})
    runner = pd.DataFrame(runner)

    # Holdout: search on training, judge on test.
    tr_hist, tr_seen = search(train, NESTED_T)
    holdout = pd.DataFrame([{"step": steps[s], "rank": r + 1, **describe(m, tr_seen, "train", train, len(tr_seen)),
                             "test_ic": ic_of(m, test).mean(), "test_t": nw_t(pd.Series(ic_of(m, test))),
                             "test_pct_pos": (ic_of(m, test) > 0).mean()}
                            for s, beam in enumerate(tr_hist) for r, m in enumerate(beam)])

    # Walk-forward: rerun the search per fold and rule; score each step's best model out of sample.
    rules = [(f"t > {NESTED_T:g}", NESTED_T)] + [
        ("None" if r is None else f"t > {r:g}", -np.inf if r is None else r) for r in NESTED_T_ALTERNATIVES]
    folds, wf_picks, wf_rows = [], [], []
    t_end = pd.Period(WF_FIRST_TRAIN_END, "Q")
    while t_end + GAP_QUARTERS + 1 <= pidx[-1]:
        tr = np.asarray(pidx <= t_end)
        te = np.asarray((pidx > t_end + GAP_QUARTERS) & (pidx <= t_end + GAP_QUARTERS + WF_STEP))
        fold = len(folds) + 1
        folds.append({"fold": fold, "train": f"{pidx[0]}-{t_end}", "test": f"{pidx[te][0]}-{pidx[te][-1]}",
                      "test_quarters": int(te.sum()), "options_passing_screen": int(screen(tr).sum())})
        single_t = nw_t_rows(np.stack([ic_cache[s][tr] for s in singles]))
        best_single = singles[int(np.argmax(single_t))]
        picks = [("Best single metric", best_single, single_t.max(), None)]
        for rule, thr in rules:
            hist, seen = search(tr, thr)
            picks += [(f"{rule} | {steps[s]}", beam[0], seen[beam[0]][0], beam) for s, beam in enumerate(hist) if beam]
        for name, m, t, beam in picks:
            wf_picks.append({"run": name, "fold": fold, "train": folds[-1]["train"], "test": folds[-1]["test"],
                             "model": label(m), "n_metrics": len(m), "train_t": t, "test_ic": ic_of(m, te).mean(),
                             "beam_test_ic": np.mean([ic_of(k, te).mean() for k in beam]) if beam else np.nan})
            for j in np.flatnonzero(te):
                wf_rows.append({"run": name, "period": str(pidx[j]), "fold": fold, "ic_pick": ic_cache[m][j],
                                "ic_beam": np.mean([ic_cache[k][j] for k in beam]) if beam else np.nan})
        t_end += WF_STEP
    folds, wf_picks, wf_q = pd.DataFrame(folds), pd.DataFrame(wf_picks), pd.DataFrame(wf_rows)
    order = list(dict.fromkeys(wf_picks["run"]))
    wf_summary = pd.DataFrame([{
        "run": run, "folds": int(g["fold"].nunique()),
        "wf_pick_ic": g["ic_pick"].mean(), "wf_pick_t": nw_t(g["ic_pick"]),
        "wf_pick_pct_pos": (g["ic_pick"] > 0).mean(),
        "wf_beam_ic": g["ic_beam"].mean(), "wf_beam_t": nw_t(g["ic_beam"]) if g["ic_beam"].notna().all() else np.nan,
        "mean_n_metrics": wf_picks.loc[wf_picks["run"] == run, "n_metrics"].mean(),
    } for run, g in sorted(wf_q.groupby("run"), key=lambda kv: order.index(kv[0]))])

    test_periods = [str(p) for p, t in zip(periods, test) if t]
    window = pd.DataFrame([{
        "sample": f"{periods[0]}-{periods[-1]}", "quarters": len(periods), "rows": len(d),
        "companies": d.index.get_level_values("Ticker").nunique(),
        "train": f"{periods[0]}-{TRAIN_END}", "test": f"{test_periods[0]}-{test_periods[-1]}",
        "options": n_opt, "flipped_families": " + ".join(FLIP_FAMILIES), "weights": " / ".join(map(str, WEIGHTS)),
        "min_single_t": np.nan if MIN_SINGLE_T is None else MIN_SINGLE_T,
        "options_passing_full": int(screen(full).sum()), "options_passing_train": int(screen(train).sum()),
        "pairs": len(pairs), "beam_width": BEAM_WIDTH, "max_size": MAX_SIZE, "nested_t": NESTED_T,
        "models_scored_full_search": n_full, "models_in_cache": len(ic_cache),
        "wf_folds": len(folds), "wf_test": f"{folds['test'].iloc[0][:6]}-{folds['test'].iloc[-1][-6:]}",
    }])

    excluded = (f"_{EXCLUDE_TAG}" if EXCLUDE_TAG
                else "".join(f"_no_{f.lower()}" for f in EXCLUDE_FAMILIES + EXCLUDE_METRICS))
    suffix = (("_half" if HALF_WEIGHT else "") + excluded
              + "".join(f"_req_{f.lower()}" for f in REQUIRE_FAMILIES)
              + "".join(f"_flip_{f.lower()}" for f in EXTRA_FLIP_FAMILIES)
              + ("" if MAX_SIZE == MAX_SIZE_DEFAULT else f"_max{MAX_SIZE}")
              + ("" if MIN_SINGLE_T is None else f"_min_t{MIN_SINGLE_T:g}"))
    dest = Path(__file__).resolve().parent / f"{SECTOR_SLUG}_beam_ic_{END_PERIOD}{suffix}"
    dest.mkdir(exist_ok=True)
    for f in dest.glob("*.csv"):
        f.unlink()  # outputs from older runs shouldn't linger
    for df, f in [(final, "final_models"), (beam_steps, "beam_steps"), (runner, "runner_ups"),
                  (final_q, "final_quarterly"), (holdout, "holdout"), (folds, "wf_folds"),
                  (wf_picks, "wf_picks"), (wf_q, "wf_quarterly"), (wf_summary, "wf_summary"), (window, "window"),
                  (singles_tbl, "singles"), (chosen_tbl, "chosen_compare"), (chosen_q, "chosen_quarterly")]:
        df.round(4).to_csv(dest / f"{f}.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    print(window.T.to_string(header=False))
    print("\nFull-sample search, kept models after each step:")
    print(beam_steps[["step", "rank", "model", "full_ic", "full_t", "full_t_adj", "min_sub_t"]].round(3)
          .to_string(index=False))
    print("\nFinal models by era:")
    print(final.drop(columns=["categories", "families"]).round(3).to_string(index=False))
    print("\nRunner-up variants:")
    print(runner.round(3).to_string(index=False) if len(runner) else "  (none)")
    print("\nHoldout (searched on training):")
    print(holdout[["step", "rank", "model", "train_ic", "train_t", "test_ic", "test_t", "test_pct_pos"]].round(3)
          .to_string(index=False))
    print("\nWalk-forward picks (rule t > 0, last step):")
    last = f"t > {NESTED_T:g} | {steps[-1]}"
    print(wf_picks[wf_picks["run"] == last][["fold", "test", "model", "train_t", "test_ic"]].round(3)
          .to_string(index=False))
    print("\nWalk-forward summary (out-of-sample IC of each run's pick, strung together):")
    print(wf_summary.round(3).to_string(index=False))
    print(f"\nWrote {dest.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()

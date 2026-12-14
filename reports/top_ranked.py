"""
Top-ranked companies under each of a sector's candidate models (models.JSON)
in the latest complete quarter of the panel.

A quarter is complete when at least COMPLETE_SHARE of the previous quarter's
in-index companies have reported it; the newest quarter is usually still being
filed, and ranking a half-reported quarter would compare companies against a
partial sector. No forward return is needed, so this runs past common.END_PERIOD.

Scores are each model's weighted average bucket (models_cfg.score): each metric's
bucket (1 = best, missing values filled as in PanelPrep.fill_missing, reversed
"~" metrics flipped) times its weight, over the sum of the weights; lower =
better. Ties share a rank, and every company tied at the cut-off is kept.

Run from the project root:
    python reports/top_ranked.py
Writes reports/<sector>_top_ranked_<period>/top_ranked.csv for every sector in
models.JSON (or only REPORT_SECTOR when it is set), one block of rows per model (git-ignored, like the other report CSVs). Company names come
from sp_return_history.csv when it exists (return_history.py; no FMP key needed),
else from the FMP profile endpoint (cached by fmp_call).
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import return_history  # noqa: E402
from common import report_sectors, slug  # noqa: E402
from models_cfg import Model, bucket, label, load_models, score  # noqa: E402
from panel_prep import PanelPrep  # noqa: E402

TOP_N = 20
COMPLETE_SHARE = 0.9


def latest_complete(panel: pd.DataFrame) -> pd.Period:
    # A company counts once it has reported AND its quarter-end price exists (market cap is
    # priced at the next calendar quarter-end, which may still be ahead for a reported quarter;
    # without it every price-based metric would be blank and land in the middle bucket).
    priced = panel["In_Index.D"].eq("Y") & panel["Mkt_Cap.D"].notna()
    counts = panel[priced].groupby(level="Period").size()
    complete = counts[counts >= COMPLETE_SHARE * counts.shift(1)]
    return complete.index[-1]


def company_name(ticker: str) -> str:
    if return_history.available():
        saved = return_history.name(ticker)
        if saved is None:
            print(f"warning: {ticker} is not in {return_history.HISTORY_FILE.name}; no name", flush=True)
        return saved or ""
    from fmp_call import API_KEY, FMP_BASE, _get_json  # needs fmp_key.txt
    records = _get_json(f"{FMP_BASE}/profile", {"symbol": ticker, "apikey": API_KEY})
    return records[0].get("companyName", "") if records else ""


def rank_sector(sector: str, models: dict[str, Model]) -> pd.DataFrame:
    prep = PanelPrep(sectors=[sector], target=None)
    d = prep.prepare()
    period = latest_complete(d)
    d = d.xs(period, level="Period")
    names = {}
    frames = []
    for name, model in models.items():
        out = pd.DataFrame({"industry_group": d["Industry_Group.D"]})
        for v in model:
            out[f"{v.key} value"] = d[v.name]
            out[f"{v.key} bucket"] = bucket(d, v, prep.n_buckets)
            out[f"{v.key} filled"] = d[f"{v.name}.F"].eq(1)
        out["score"] = score(d, model, prep.n_buckets)
        out["rank"] = out["score"].rank(method="min").astype(int)
        out = out[out["rank"] <= TOP_N].sort_values(["rank", "score"]).reset_index()
        for t in out["Ticker"]:
            if t not in names:
                names[t] = company_name(t)
        out.insert(0, "period", str(period))
        out.insert(1, "sector", sector)
        out.insert(2, "model", name)
        out.insert(3, "metrics", label(model))
        out.insert(4, "companies", len(d))
        out.insert(6, "name", out["Ticker"].map(names))
        frames.append(out.rename(columns={"Ticker": "ticker"}))
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    all_models = load_models()
    for sector in report_sectors(all_models):
        models = all_models[sector]
        top = rank_sector(sector, models)
        dest = Path(__file__).resolve().parent / f"{slug(sector)}_top_ranked_{top['period'].iloc[0]}"
        dest.mkdir(exist_ok=True)
        top.round(4).to_csv(dest / "top_ranked.csv", index=False)
        for name, g in top.groupby("model", sort=False):
            print(f"\n{sector} {name} ({g['period'].iloc[0]}, {g['companies'].iloc[0]} companies): {g['metrics'].iloc[0]}")
            print(g[["rank", "ticker", "name", "industry_group", "score"]].to_string(index=False))


if __name__ == "__main__":
    main()

"""
Rerun the standard reports for every sector with models in models.JSON:
factor_ic and model_ic per sector, then top_ranked, backtest and quarterly_paths.

Beam searches and add-on tests are not rerun (they take longer and each sector
used its own settings; see reports/README.md).

Needs sp500_panel.csv, and either sp_return_history.csv (return_history.py: the
prices and company names top_ranked, backtest and quarterly_paths use) or
fmp_key.txt to fetch them from FMP.

Run from the project root:
    python reports/run_all.py                      # every sector
    python reports/run_all.py --sector Energy      # one sector
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models_cfg import load_models  # noqa: E402

HERE = Path(__file__).resolve().parent


def run(script: str, sector: str | None) -> None:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    env.pop("REPORT_SECTOR", None)
    if sector:
        env["REPORT_SECTOR"] = sector
    start = time.time()
    done = subprocess.run([sys.executable, str(HERE / script)], cwd=ROOT, env=env,
                          capture_output=True, text=True, encoding="utf-8")
    if done.returncode:
        sys.exit(f"{script} ({sector or 'all sectors'}) failed:\n{done.stderr[-3000:]}")
    print(f"  {script:<14} {sector or 'all sectors':<24} {time.time() - start:6.0f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sector", help="only this sector (as named in models.JSON)")
    args = parser.parse_args()
    sectors = list(load_models())
    if args.sector:
        if args.sector not in sectors:
            sys.exit(f"No models for {args.sector!r} in models.JSON (sectors: {', '.join(sectors)})")
        sectors = [args.sector]
    if not (ROOT / "sp_return_history.csv").exists() and not (ROOT / "fmp_key.txt").exists():
        sys.exit("Needs sp_return_history.csv (prices and names) or fmp_key.txt to fetch them from FMP")
    for sector in sectors:
        run("factor_ic.py", sector)
        run("model_ic.py", sector)
    run("top_ranked.py", args.sector)
    run("backtest.py", args.sector)
    run("quarterly_paths.py", args.sector)
    print("Done: outputs in reports/<sector>_factor_ic_2025Q2, _model_ic_2025Q2, _top_ranked_<period>, _backtest_2025, _quarterly_2025")


if __name__ == "__main__":
    main()

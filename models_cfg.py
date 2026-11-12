"""
Loader for models.JSON: each sector's candidate models, by name.

    {Sector: {Model: {"Var1": {Name, Category, Family, Weight, Reversed}, "Var2": ...}}}

Name is a metrics.JSON metric. Weight 1.0 = full weight, 0.5 = half. Reversed =
ranked the opposite way to its metrics.JSON Direction: actual ranks are flipped,
filled ranks (missing -> middle, Bottom_If -> bottom) are kept, as for the "~"
metrics of combo_ic and beam_ic.

A model's score is the weighted average of its metrics' buckets (1 = best), so
lower is better.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

MODELS_FILE = Path(__file__).resolve().parent / "models.JSON"


@dataclass(frozen=True)
class Var:
    name: str
    weight: float
    reversed: bool
    category: str
    family: str

    @property
    def key(self) -> str:
        """The metric as the reports write it: "~" marks a reversed metric."""
        return ("~" if self.reversed else "") + self.name


Model = list[Var]


def load_models(path: Path = MODELS_FILE) -> dict[str, dict[str, Model]]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return {sector: {name: [Var(v["Name"], float(v["Weight"]), bool(v.get("Reversed", False)), v["Category"],
                                v["Family"]) for _, v in sorted(vs.items(), key=lambda kv: int(kv[0].removeprefix("Var")))]
                     for name, vs in models.items()}
            for sector, models in raw.items()}


def sector_models(sector: str) -> dict[str, Model]:
    return load_models().get(sector, {})


def label(model: Model) -> str:
    """E.g. "Payout_Ratio_5Yr + RD_Sales_1Yr_Unv + CFOPS_CAGR_3Yr (1/2)"."""
    def w(v: Var) -> str:
        return "" if v.weight == 1 else " (1/2)" if v.weight == 0.5 else f" (x{v.weight:g})"
    return " + ".join(v.key + w(v) for v in model)


def bucket(d: pd.DataFrame, v: Var, n_buckets: int) -> pd.Series:
    b = d[f"{v.name}.R"]
    return b.where(d[f"{v.name}.F"].eq(1), n_buckets + 1 - b) if v.reversed else b


def score(d: pd.DataFrame, model: Model, n_buckets: int) -> pd.Series:
    """Weighted average bucket per row (lower = better)."""
    return sum(v.weight * bucket(d, v, n_buckets) for v in model) / sum(v.weight for v in model)

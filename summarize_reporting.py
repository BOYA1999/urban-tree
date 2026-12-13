"""Summarise paired screening outcomes from derived tables without spatial inputs."""
from pathlib import Path
import sys

import pandas as pd

RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "revision_response_20261120" / "results"


def report():
    if not (RESULTS / "block_rules.csv").is_file():
        raise FileNotFoundError(f"No reporting tables in {RESULTS}. Run the analysis or pass the Results folder. See README.md.")
    rules = pd.read_csv(RESULTS / "block_rules.csv")
    primary = rules.query("scope == 'primary' and cutoff_pct == 30").copy()
    primary["reduction"] = primary.area_gross_pct - primary.resident_gross_pct
    primary["joint"] = (primary.reduction > 1e-9) & (
        primary.resident_net_pp.abs() - primary.area_net_pp.abs() > 1e-9)
    standard = primary.query("row_shift_m == 0 and col_shift_m == 0")
    print("Median switching (%) and joint trade-off counts at 30%")
    print(standard.groupby("product").agg(
        area=("area_gross_pct", "median"), resident=("resident_gross_pct", "median"),
        minimum=("majority_gross_pct", "median"), tradeoff=("joint", "sum")))
    print("Origin-specific ranges of paired median reductions (pp) and joint counts")
    origins = primary.groupby(["product", "row_shift_m", "col_shift_m"]).agg(
        reduction=("reduction", "median"), tradeoff=("joint", "sum"))
    print(origins.groupby("product").agg(["min", "max"]))
    print("Median paired reduction (pp) with one sampling region omitted at a time")
    for region in sorted(standard.region.unique()):
        reduced = standard[standard.region != region]
        print(region, reduced.groupby("product").reduction.median().to_dict())
    print("Local maps at the standard origin")
    local = rules.query("scope != 'primary' and row_shift_m == 0 and col_shift_m == 0 and cutoff_pct == 30")
    print(local[~local["product"].isin(["worldcover", "impact"])].to_string(index=False))
    crossed = pd.read_csv(RESULTS / "crossed_cutoffs.csv")
    for city, frame in crossed.groupby("city"):
        table = frame.pivot(index=["sample", "rule", "row_shift_m", "col_shift_m"],
                            columns="product", values="net_pp")
        local = next(m for m in table if m not in ("worldcover", "impact"))
        low, high = table.min(axis=1), table.max(axis=1)
        table["any_split"] = (low < 0) & (high > 0)
        table["local_opposes_both"] = ((table[local] * table.worldcover < 0) &
                                       (table[local] * table.impact < 0))
        table["spread_pp"] = high - low
        print(city, table.groupby(["sample", "rule"]).agg(
            split=("any_split", "sum"), opposed=("local_opposes_both", "sum"),
            spread=("spread_pp", "median")), sep="\n")
    releases = pd.read_csv(RESULTS / "worldcover_releases.csv")
    releases["reduction"] = releases.area_gross_pct - releases.resident_gross_pct
    releases["joint"] = ((releases.reduction > 1e-9) &
                         (releases.resident_net_pp.abs() - releases.area_net_pp.abs() > 1e-9))
    print("WorldCover releases on the same 2020 population")
    print(releases.groupby("year").agg(
        population=("population", "sum"), cells=("n_cells", "sum"),
        shift=("shift_pp", "median"), positive=("shift_pp", lambda x: (x > 0).sum()),
        area=("area_gross_pct", "median"), resident=("resident_gross_pct", "median"),
        minimum=("majority_gross_pct", "median"), gain=("reduction", "median"),
        improved=("reduction", lambda x: (x > 1e-9).sum()), joint=("joint", "sum")).to_string())


if __name__ == "__main__":
    report()

from pathlib import Path
import subprocess
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parent
STEPS = (
    ("code/analysis.py",),
    ("code/summarize.py",),
    ("revision_20261120/code/neighbourhood.py",),
    ("revision_20261120/code/local_reference.py",),
    ("revision_external_20261120/code/compare_external.py",),
    ("revision_review_20261120/code/review_analysis.py",),
    ("revision_response_20261120/code/followup.py",),
    ("revision_response_20261120/code/reporting_rules.py",),
    ("revision_response_20261120/code/compare_releases.py",),
    ("code/measure_meridional_spans.py", "revision_response_20261120/results/geometry.csv",
     "revision_response_20261120/results/geometry_meridional_spans.csv"),
)
LOCAL_MAPS = {
    "revision_20261120": ("nyc2017", "nyc2021", "toronto2018"),
    "revision_external_20261120": ("london2020_22", "paris2021", "melbourne2021", "saopaulo2017"),
    "revision_review_20261120": ("melbourne2022_catchments", "saopaulo2017_municipal"),
}

TABLES = (
    ("revision_response_20261120/results", "Results", (
        "agreement", "bootstrap", "eligibility", "geometry", "local_grid", "local_quantiles",
        "map_levels", "partial", "sensitivity", "thresholds", "geometry_meridional_spans",
        "block_rules", "crossed_cutoffs", "rule_summary", "worldcover_releases",
    )),
    ("results", "Original_analyses/Same_cell", (
        "city_grid_origin_summary", "city_metrics", "common_land_sensitivity",
        "grid_origin_sensitivity", "regions", "thresholds",
    )),
    ("revision_20261120/results", "Original_analyses/Fixed_neighbourhood", (
        "fixed_neighbourhood_cities", "fixed_neighbourhood_summary", "local_reference_comparison",
    )),
    ("revision_review_20261120/results", "Original_analyses/Local_maps", (
        "reporting_domains", "threshold_sensitivity", "paired_attainment",
    )),
    ("revision_external_20261120/results", "Original_analyses/Local_maps", (
        "local_map_comparison",
    )),
)


def reproduce(reference=None):
    if not (ROOT / "data/centre_sample.csv").is_file():
        raise FileNotFoundError("See README.md for the spatial inputs and the table-only check.")
    cities = pd.read_csv(ROOT / "data/centre_sample.csv")
    if len(cities) != 40 or cities.id.nunique() != 40:
        raise ValueError("Expected 40 distinct centres in data/centre_sample.csv.")
    inputs = [ROOT / f"data/{product}/{i}.npz" for product in ("worldcover", "impact", "worldcover2021") for i in cities.id]
    inputs.extend(ROOT / f"{stage}/data/{name}.npz" for stage, names in LOCAL_MAPS.items() for name in names)
    missing = [p.relative_to(ROOT).as_posix() for p in inputs if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Prepared input files are missing. See README.md. Examples: {', '.join(missing[:5])}")

    outputs = [(ROOT / folder / f"{name}.csv", Path(ref) / f"{name}.csv")
               for folder, ref, names in TABLES for name in names]
    if reference is not None:
        for _, name in outputs:
            if not (reference / name).is_file():
                raise FileNotFoundError(reference / name)
    for step in STEPS:
        print(f"Running {step[0]}", flush=True)
        subprocess.run([sys.executable, "-X", "utf8", *step], cwd=ROOT, check=True)

    for actual, name in outputs:
        if not actual.is_file():
            raise FileNotFoundError(actual)
        if reference is not None:
            pd.testing.assert_frame_equal(pd.read_csv(actual), pd.read_csv(reference / name),
                                          check_exact=False, rtol=1e-9, atol=1e-9, obj=str(name))
    if reference is None:
        print(f"Generated {len(outputs)} tables. No reference comparison requested.")
    else:
        print(f"Reproduced and checked {len(outputs)} tables against the supplied reference outputs.")


if __name__ == "__main__":
    reproduce(Path(sys.argv[1]) if len(sys.argv) > 1 else None)

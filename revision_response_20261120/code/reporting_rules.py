"""Paired reporting rules at a fixed 300 m field and crossed threshold diagnostics."""
from itertools import product

import numpy as np
import pandas as pd

from followup import (COUNT, DATA, OUT, PRODUCTS, REFERENCE_CITIES, arrays, domains,
                      grid_index, grow, kernel, resident_quantiles, threshold)


def fields(city):
    maps = {m: arrays(DATA / m / f"{city.id}.npz") for m in PRODUCTS}
    wc = maps["worldcover"]
    row, col, p, core = (wc[k] for k in ("row", "col", "population", "core"))
    rr, cc = row - row.min(), col - col.min()
    grid = np.zeros((int(rr.max()) + 1, int(cc.max()) + 1))
    near, far = [kernel(city.longitude, city.latitude, r) for r in (300, 500)]

    def moving(values, window):
        grid[rr, cc] = values
        return grow(grid, window)[rr, cc]

    land = (p >= 0) & (wc["land"] == 100) & (maps["impact"]["land"] == 100)
    keep = land & (moving(core, far) == far.sum())
    trees = {}
    for m, src in maps.items():
        keep &= moving(src["valid"], far) >= 95 * far.sum()
        trees[m] = moving(src["tree"], near)
    z = {m: trees[m][keep] / moving(src["land"], near)[keep] for m, src in maps.items()}
    yield "primary", keep, z, None
    if city.id not in REFERENCE_CITIES:
        return
    for label, local in domains(city, existing_only=False):
        if label not in ("original", "expanded"):
            continue
        common = land & core
        for src in local.values():
            common &= src["land"] == COUNT
        keep = moving(common, near) == near.sum()
        totals = {m: v[keep] for m, v in trees.items()}
        totals.update({m: moving(src["tree"], near)[keep] for m, src in local.items()})
        denom = {m: near.sum() * 100 for m in maps}
        denom.update({m: near.sum() * int(src.get("tree_denominator", COUNT)) for m, src in local.items()})
        yield label, keep, {m: v / denom[m] for m, v in totals.items()}, (totals, denom)


def label_loss(group, people, p, fine, area, resident, t):
    above = np.bincount(group, weights=p * (fine >= t))
    below = people - above
    unit = 100 / people.sum()
    result = {"fine_pct": unit * above.sum()}
    for name, labels in (("area", area >= t), ("resident", resident >= t), ("majority", above >= below)):
        up = unit * below[labels].sum()
        down = unit * above[~labels].sum()
        result[name + "_gross_pct"] = up + down
        result[name + "_net_pp"] = up - down
    lower = unit * np.minimum(above, below).sum()
    assert abs(lower - result["majority_gross_pct"]) < 1e-9
    assert lower <= min(result["area_gross_pct"], result["resident_gross_pct"]) + 1e-9
    return result


def examine(city):
    wc = arrays(DATA / "worldcover" / f"{city.id}.npz")
    for scope, keep, covers, local in fields(city):
        r, c, p = (wc[k][keep] for k in ("row", "col", "population"))
        p = p.astype(float)
        cross = scope == "original" and city.id in (5816, 2878)
        if cross:
            positive = np.logical_and.reduce([z > 0 for z in covers.values()])
            subsets = {"all": np.ones(len(p), bool), "positive": positive}
            cuts = {m: resident_quantiles(z[positive], p[positive]) for m, z in covers.items()}
        for a, b in product(range(10), repeat=2):
            g = grid_index((r - a) // 10, (c - b) // 10)
            size = np.bincount(g)
            people = np.bincount(g, weights=p)
            key = dict(id=city.id, city=city.city, region=city.region, scope=scope,
                       row_shift_m=a*100, col_shift_m=b*100)
            for m, z in covers.items():
                if local is None:
                    area = np.bincount(g, weights=z * 100) / (100 * np.maximum(size, 1))
                else:
                    totals, denom = local
                    area = np.bincount(g, weights=totals[m]) / (denom[m] * np.maximum(size, 1))
                resident = np.divide(np.bincount(g, weights=z*p), people,
                                     out=np.zeros_like(people), where=people > 0)
                mean_error = 100 * (people @ resident - p @ z) / people.sum()
                assert abs(mean_error) < 1e-9
                for t in ((25, 30, 35) if a == b == 0 else (30,)):
                    yield "block_rules", key | dict(product=m, cutoff_pct=t, population=p.sum(),
                        resident_mean_error_pp=mean_error) | label_loss(g, people, p, z, area, resident, t/100)
                if cross:
                    for sample, take in subsets.items():
                        weights = p[take] * (100 / p[take].sum())
                        for rule, t in [("fixed30", .30)] + [(f"P{round(100*q)}", v) for q, v in cuts[m].items()]:
                            yield "crossed_cutoffs", key | dict(product=m, sample=sample, rule=rule,
                                population_pct=100*p[take].sum()/p.sum()) | threshold(z[take], area[g[take]], weights, t)


def summaries(rules):
    primary = rules.query("scope == 'primary' and row_shift_m == 0 and col_shift_m == 0")
    rng = np.random.default_rng(20261213)
    cities = primary.query("product == 'worldcover' and cutoff_pct == 30").sort_values("id")
    draws = np.column_stack([rng.choice(ix, (10000, len(ix))) for ix in cities.groupby("region").indices.values()])
    for (m, t), df in primary.groupby(["product", "cutoff_pct"]):
        df = df.sort_values("id")
        np.testing.assert_array_equal(cities.id, df.id)
        area = df.area_gross_pct.to_numpy()
        resident = df.resident_gross_pct.to_numpy()
        minimum = df.majority_gross_pct.to_numpy()
        for metric, v in (("area", area), ("resident", resident), ("minimum", minimum),
                          ("area_minus_resident", area - resident), ("area_minus_minimum", area - minimum)):
            lo, hi = np.quantile(np.median(v[draws], axis=1), [.025, .975])
            yield dict(product=m, cutoff_pct=t, metric=metric, median=np.median(v), lo=lo, hi=hi,
                       centres_above_zero=int((v > 1e-9).sum()), centres_below_zero=int((v < -1e-9).sum()))


if __name__ == "__main__":
    rows = {"block_rules": [], "crossed_cutoffs": []}
    for city in pd.read_csv(DATA / "centre_sample.csv").itertuples(index=False):
        for dataset, record in examine(city):
            rows[dataset].append(record)
        print(city.city, flush=True)
    rows["rule_summary"] = list(summaries(pd.DataFrame(rows["block_rules"])))
    OUT.mkdir(exist_ok=True)
    for name, records in rows.items():
        print(name, len(records))
        pd.DataFrame(records).to_csv(OUT / f"{name}.csv", index=False, float_format="%.12g")

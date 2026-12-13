"""Compare WorldCover releases with matched eligibility and fixed 2020 population."""
import json

import numpy as np
import pandas as pd

from followup import DATA, OUT, arrays, grid_index, grow, kernel
from reporting_rules import label_loss, fields


def paired_releases(city):
    old = arrays(DATA / "worldcover" / f"{city.id}.npz")
    new = arrays(DATA / "worldcover2021" / f"{city.id}.npz")
    for key in ("row", "col"):
        np.testing.assert_array_equal(old[key], new[key])
    row, col = old["row"], old["col"]
    rr, cc = row - row.min(), col - col.min()
    grid = np.zeros((int(rr.max()) + 1, int(cc.max()) + 1))

    def moving(values, mask):
        grid[rr, cc] = values
        return grow(grid, mask)[rr, cc]

    _, base, _, _ = next(fields(city))
    far = kernel(city.longitude, city.latitude, 500)
    near = kernel(city.longitude, city.latitude, 300)
    keep = base & (new["land"] == 100) & (moving(new["valid"], far) >= 95 * far.sum())
    p = old["population"][keep].astype(float)
    group = grid_index(row[keep] // 10, col[keep] // 10)
    people = np.bincount(group, weights=p)
    size = np.maximum(np.bincount(group), 1)
    for year, src in ((2020, old), (2021, new)):
        z = moving(src["tree"], near)[keep] / moving(src["land"], near)[keep]
        area = np.bincount(group, weights=z * 100) / (100 * size)
        resident = np.divide(np.bincount(group, weights=p*z), people,
                             out=np.zeros_like(people), where=people > 0)
        assert np.isclose(people @ resident, p @ z, rtol=1e-12)
        yield dict(id=city.id, city=city.city, region=city.region, year=year,
                   n_cells=len(p), population=p.sum(), base_population=old["population"][base].sum(dtype=float),
                   shift_pp=100*np.average(area[group]-z, weights=p),
                   tiles=" ".join(url.split("/")[-1] for url in json.loads(src["sources"].item()))) | \
            label_loss(group, people, p, z, area, resident, .30)


if __name__ == "__main__":
    cities = pd.read_csv(DATA / "centre_sample.csv")
    table = pd.DataFrame(row for city in cities.itertuples() for row in paired_releases(city))
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / "worldcover_releases.csv", index=False, float_format="%.12g")

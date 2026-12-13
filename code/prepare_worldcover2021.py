"""Align the 2021 WorldCover tree class to the 2020 study cells."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from prepare import DATA, X0, Y0, class_counts

OUT = DATA / "worldcover2021"


def prepare(identifier):
    target = OUT / f"{identifier}.npz"
    if target.is_file():
        return
    with np.load(DATA / "worldcover" / f"{identifier}.npz") as base:
        row, col = base["row"], base["col"]
        urls = [url.replace("v100", "v200").replace("2020", "2021")
                for url in json.loads(base["sources"].item())]
    x = X0 + int(col.min()) * 100
    y = Y0 - int(row.min()) * 100
    shape = (int(np.ptp(row)) + 1, int(np.ptp(col)) + 1)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="40",
                      GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="1", GDAL_CACHEMAX=192*1024*1024):
        counts = class_counts(urls, from_origin(x, y, 10, 10), (10*shape[0], 10*shape[1]), 10, 80, ())
    valid, land, tree = (v[row - row.min(), col - col.min()] for v in counts)
    assert np.all(tree <= land) and np.all(land <= valid) and valid.mean() >= 95
    temp = target.with_suffix(".part.npz")
    np.savez_compressed(temp, row=row, col=col, tree=tree, land=land, valid=valid,
                        sources=json.dumps(urls))
    temp.replace(target)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cities = pd.read_csv(DATA / "centre_sample.csv")
    failed = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {pool.submit(prepare, row.id): row.city for row in cities.itertuples()}
        for job in as_completed(jobs):
            if job.exception():
                failed.append((jobs[job], str(job.exception())))
                print(failed[-1], flush=True)
            else:
                print(jobs[job], flush=True)
    if failed:
        raise RuntimeError(failed)

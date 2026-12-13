from pathlib import Path
import sys

import numpy as np
import pandas as pd
from pyproj import Geod, Transformer

if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:])
    sites = pd.read_csv(source)
    to_grid = Transformer.from_crs(4326, "ESRI:54009", always_xy=True)
    to_wgs84 = Transformer.from_crs("ESRI:54009", 4326, always_xy=True)
    lon = sites.longitude.to_numpy()
    x, y = to_grid.transform(lon, sites.latitude.to_numpy())
    north = 9_000_000 - 1000 * np.floor((9_000_000 - y) / 1000)
    south_lat = to_wgs84.transform(x, north - 1000)[1]
    north_lat = to_wgs84.transform(x, north)[1]
    span = Geod(ellps="WGS84").inv(lon, south_lat, lon, north_lat)[2]
    assert len(span) == 40 and np.isfinite(span).all()
    result = sites[["id", "city"]].assign(north_lat=north_lat, south_lat=south_lat,
                                         meridional_span_m=span)
    output.parent.mkdir(exist_ok=True)
    result.to_csv(output, index=False, float_format="%.10g")

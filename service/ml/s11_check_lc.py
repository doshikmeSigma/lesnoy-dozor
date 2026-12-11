import numpy as np
import pandas as pd
import rasterio
from core.config import ARTIFACTS, RASTERS

df = pd.read_parquet(ARTIFACTS / "dataset_1d.parquet")
for c in ["lc_forest_frac_1km", "lc_grass_frac_1km", "lc_wetland_frac_1km"]:
    s = df[c]
    print(c, "nan%", round(float(s.isna().mean()), 3), "nunique", int(s.nunique()),
          "mean", round(float(s.mean()), 4), "min", round(float(s.min()), 4), "max", round(float(s.max()), 4))
for v in ("forest", "grass", "wetland"):
    with rasterio.open(RASTERS / "landcover" / f"{v}.tif") as ds:
        a = ds.read(1)
        valid = a[a != ds.nodata]
        print(v, "tif valid%", round(float(valid.size / a.size), 3),
              "mean", round(float(valid.mean()), 4) if valid.size else None,
              "max", round(float(valid.max()), 4) if valid.size else None)
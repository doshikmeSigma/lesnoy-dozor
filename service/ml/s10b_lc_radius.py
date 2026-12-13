import numpy as np
from scipy.ndimage import uniform_filter
from core.config import RASTERS
from core import grid

def main():
    d = RASTERS / "landcover"
    for var in ("forest", "grass", "wetland"):
        frac, tr = grid.read_tif(d / f"{var}.tif")
        valid = np.isfinite(frac)
        f = np.where(valid, frac, 0.0).astype(np.float32)
        v = valid.astype(np.float32)
        for radius, k in ((3, 15), (5, 27)):
            s = uniform_filter(f, size=k)
            c = uniform_filter(v, size=k)
            out = np.where(c > 1e-6, s / np.maximum(c, 1e-6), grid.NODATA).astype(np.float32)
            out[~valid] = grid.NODATA
            grid.write_tif(d / f"{var}_{radius}km.tif", out, tr)
            print(f"{var}_{radius}km готов")
    print("landcover 3/5 km готово")

if __name__ == "__main__":
    main()
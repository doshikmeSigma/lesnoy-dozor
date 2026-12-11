import time
import numpy as np
import rasterio
from rasterio import Affine
from rasterio.warp import reproject, Resampling
from scipy.ndimage import uniform_filter
from shapely.geometry import shape
from core.config import RASTERS
from core import geo, grid

URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{t}_Map.tif"
RES = 0.0027


def tname(la, lo):
    return f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}"


def main():
    t0 = time.time()
    outdir = RASTERS / "landcover"
    b = shape(geo.load_region()["geometry"]).bounds
    lats = range(int(np.floor(b[1] / 3) * 3), int(np.ceil(b[3] / 3) * 3), 3)
    lons = range(int(np.floor(b[0] / 3) * 3), int(np.ceil(b[2] / 3) * 3), 3)
    tr, W, H, bb = grid.grid_for(b, RES)
    cls = np.zeros((H, W), np.uint8)
    n = 0
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                      GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="2"):
        for la in lats:
            for lo in lons:
                t = tname(la, lo)
                try:
                    with rasterio.open("/vsicurl/" + URL.format(t=t)) as ds:
                        factor = max(1, int(round(RES / ds.res[0])))
                        oh = max(1, ds.height // factor)
                        ow = max(1, ds.width // factor)
                        a = ds.read(1, out_shape=(oh, ow), resampling=Resampling.nearest)
                        st = ds.transform * Affine.scale(ds.width / ow, ds.height / oh)
                    reproject(source=a, destination=cls, src_transform=st, src_crs="EPSG:4326",
                              dst_transform=tr, dst_crs="EPSG:4326", src_nodata=0, dst_nodata=0,
                              resampling=Resampling.nearest, init_dest_nodata=False)
                    n += 1
                    print(f"тайл {n}: {t} nonzero={int((a > 0).sum())}", flush=True)
                except Exception as e:
                    print(f"тайл {t} пропуск: {e}", flush=True)
    nz = float((cls > 0).mean())
    print(f"cls nonzero%={nz:.3f}")
    if nz < 0.3:
        raise RuntimeError("WorldCover покрыл <30% сетки: проверь чтение тайлов")
    size = int(round(2000 / (RES * 111320))) | 1
    for name, m in {"forest": np.isin(cls, [10, 20]), "grass": cls == 30, "wetland": cls == 90}.items():
        frac = uniform_filter(m.astype(np.float32), size=size)
        frac[cls == 0] = grid.NODATA
        grid.write_tif(outdir / f"{name}.tif", frac, tr)
    print(f"Landcover готов за {time.time() - t0:.0f} с, тайлов {n}")


if __name__ == "__main__":
    main()
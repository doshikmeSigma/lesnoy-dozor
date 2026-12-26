import math
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.features import rasterize, geometry_mask
from rasterio.warp import reproject, Resampling
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from PIL import Image
from core.config import RISK_LOW, RISK_HIGH

NODATA = -9999.0

def grid_for(bounds, res):
    w = math.floor(bounds[0] / res) * res
    s = math.floor(bounds[1] / res) * res
    e = math.ceil(bounds[2] / res) * res
    n = math.ceil(bounds[3] / res) * res
    width = max(1, int(round((e - w) / res)))
    height = max(1, int(round((n - s) / res)))
    return from_origin(w, n, res, res), width, height, (w, s, e, n)

def write_tif(path, arr, transform):
    arr = np.asarray(arr, dtype=np.float32)
    bands = 1 if arr.ndim == 2 else arr.shape[0]
    data = arr[None, ...] if arr.ndim == 2 else arr
    with rasterio.open(str(path), "w", driver="GTiff", height=data.shape[1], width=data.shape[2],
                       count=bands, dtype="float32", crs="EPSG:4326", transform=transform,
                       nodata=NODATA, compress="deflate") as dst:
        dst.write(data)

def read_tif(path):
    with rasterio.open(str(path)) as ds:
        arr = ds.read()
        arr = np.where(arr == ds.nodata, np.nan, arr) if ds.nodata is not None else arr
        return (arr[0] if arr.shape[0] == 1 else arr), ds.transform

def sample_tif(path, xs, ys):
    with rasterio.open(str(path)) as ds:
        vals = np.array(list(ds.sample(zip(xs, ys))))
    vals = np.where(vals == NODATA, np.nan, vals)
    return vals[:, 0] if vals.shape[1] == 1 else vals

def rasterize_geoms(geoms, transform, shape, values=None, all_touched=True):
    if not len(geoms):
        return np.zeros(shape, dtype=np.float32) if values is not None else np.zeros(shape, bool)
    if values is None:
        return rasterize([(g, 1) for g in geoms], out_shape=shape, transform=transform,
                         fill=0, dtype="uint8", all_touched=True).astype(bool)
    return rasterize(list(zip(geoms, values)), out_shape=shape, transform=transform,
                     fill=0, dtype="float32", all_touched=all_touched)

def mask_by_geom(arr, transform, geom):
    outside = geometry_mask([geom], out_shape=arr.shape[-2:], transform=transform, invert=False)
    arr = arr.copy()
    arr[..., outside] = NODATA
    return arr

def meters_per_deg(transform, shape):
    lat_c = transform.f + transform.e * shape[0] / 2
    dy = abs(transform.e) * 111132.0
    dx = transform.a * 111320.0 * math.cos(math.radians(lat_c))
    return dy, dx

def edt_meters(mask, transform):
    if not mask.any():
        return np.full(mask.shape, 1e6, dtype=np.float32)
    dy, dx = meters_per_deg(transform, mask.shape)
    return distance_transform_edt(~mask, sampling=(dy, dx)).astype(np.float32)

def nearest_values(mask, value_grid):
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.float32)
    ind = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return value_grid[tuple(ind)].astype(np.float32)

def idw(src_lonlat, values, transform, shape, k=4, power=2.0):
    h, w = shape
    lat0 = transform.f + transform.e * h / 2
    scale = math.cos(math.radians(lat0))
    src = np.column_stack([np.asarray(src_lonlat)[:, 0] * scale, np.asarray(src_lonlat)[:, 1]])
    values = np.asarray(values, dtype=np.float64)
    tree = cKDTree(src)
    kk = min(k, len(src))
    out = np.empty((h, w), dtype=np.float32)
    xs = (transform.c + (np.arange(w) + 0.5) * transform.a) * scale
    for r0 in range(0, h, 256):
        r1 = min(h, r0 + 256)
        ys = transform.f + (np.arange(r0, r1) + 0.5) * transform.e
        gx, gy = np.meshgrid(xs, ys)
        pts = np.column_stack([gx.ravel(), gy.ravel()])
        d, idx = tree.query(pts, k=kk)
        if kk == 1:
            d, idx = d[:, None], idx[:, None]
        d = np.maximum(d, 1e-9)
        wts = 1.0 / d ** power
        out[r0:r1] = ((values[idx] * wts).sum(1) / wts.sum(1)).reshape(r1 - r0, w)
    return out

def resample(src_arr, src_transform, dst_transform, dst_shape, method="bilinear"):
    dst = np.full(dst_shape, np.nan, dtype=np.float32)
    reproject(source=np.nan_to_num(src_arr, nan=NODATA).astype(np.float32), destination=dst,
              src_transform=src_transform, dst_transform=dst_transform,
              src_crs="EPSG:4326", dst_crs="EPSG:4326", src_nodata=NODATA, dst_nodata=np.nan,
              resampling=Resampling.bilinear if method == "bilinear" else Resampling.average)
    return dst

ELEV_BREAKS = [0, 200, 400, 600, 800, 1000, 1200, 1500, 2000, 3000]
ELEV_COLORS = [(34,139,34),(85,165,60),(154,205,50),(222,214,120),(222,184,100),
               (205,150,80),(180,120,70),(160,100,60),(128,0,32)]
SLOPE_BREAKS = [0, 2, 5, 10, 15, 25, 90]
SLOPE_COLORS = [(235,235,220),(200,220,160),(240,210,110),(235,160,70),(210,100,50),(150,40,40)]
ASPECT_LABELS = ["Северная","СВ","Восточная","ЮВ","Южная","ЮЗ","Западная","СЗ","Плоская"]
ASPECT_COLORS = [(70,110,220),(90,170,220),(120,200,120),(200,220,90),(230,120,60),
                 (220,80,120),(150,90,200),(90,90,180),(190,190,190)]
RISK_COLORS = [(40,150,60),(70,170,60),(110,190,60),(160,205,60),(210,215,60),
               (245,205,60),(245,165,60),(240,120,60),(225,75,60),(200,30,30)]

def _hex(c):
    return "#%02x%02x%02x" % tuple(int(x) for x in c[:3])

def colorize(arr, kind):
    a = np.asarray(arr, dtype=np.float32)
    valid = np.isfinite(a) & (a != NODATA)
    safe = np.where(valid, a, 0.0)
    rgba = np.zeros(a.shape + (4,), dtype=np.uint8)
    legend = {"kind": kind, "classes": []}
    if kind == "risk":
        cls = np.clip((safe * 10).astype(int), 0, 9)
        for i in range(10):
            rgba[valid & (cls == i)] = (*RISK_COLORS[i], 150 + i * 5)
            legend["classes"].append({"label": f"{i / 10:.1f}–{(i + 1) / 10:.1f}", "color": _hex(RISK_COLORS[i])})
    elif kind in ("elev", "slope"):
        breaks, cols = (ELEV_BREAKS, ELEV_COLORS) if kind == "elev" else (SLOPE_BREAKS, SLOPE_COLORS)
        unit = "м" if kind == "elev" else "°"
        cls = np.digitize(safe, breaks[1:-1])
        for i in range(len(breaks) - 1):
            c = cols[i]
            lo, hi = breaks[i], breaks[i + 1]
            rgba[valid & (cls == i)] = (*c, 200)
            legend["classes"].append({"label": f"{lo}–{hi} {unit}", "color": _hex(c)})
    elif kind == "aspect":
        cls = np.where(safe < 0, 8, ((safe + 22.5) % 360 // 45).astype(int))
        for i, c in enumerate(ASPECT_COLORS):
            rgba[valid & (cls == i)] = (*c, 200)
            legend["classes"].append({"label": ASPECT_LABELS[i], "color": _hex(c)})
    else:
        v = a[valid]
        lo, hi = (float(np.nanmin(v)), float(np.nanmax(v))) if v.size else (0.0, 1.0)
        t = np.clip((safe - lo) / (hi - lo + 1e-9), 0, 1)
        rgba[..., 0] = (255 * t).astype(np.uint8)
        rgba[..., 2] = (255 * (1 - t)).astype(np.uint8)
        rgba[..., 1] = 60
        rgba[..., 3] = np.where(valid, 180, 0)
        legend["classes"] = [{"label": f"{lo:.1f} … {hi:.1f}", "color": "#8040a0"}]
    rgba[~valid, 3] = 0
    return rgba, legend

def mercator_rows(rgba, bounds):
    """Перекладывает строки с равномерной широты в проекцию карты (Web Mercator)."""
    _, s, _, n = bounds
    h = rgba.shape[0]
    y = lambda lat: math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))
    ys = y(n) - (np.arange(h) + 0.5) / h * (y(n) - y(s))
    lats = np.degrees(2 * np.arctan(np.exp(ys)) - math.pi / 2)
    return rgba[np.clip(((n - lats) / (n - s) * h).astype(int), 0, h - 1)]

def save_png(arr, kind, path, bounds=None):
    rgba, legend = colorize(arr, kind)
    if bounds is not None:
        rgba = mercator_rows(rgba, bounds)
    Image.fromarray(rgba, "RGBA").save(str(path))
    return legend
import argparse
import gzip
import json
import math
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import numpy as np
import requests
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
from rasterio.features import geometry_mask
from shapely.geometry import shape, box
from core.config import RASTERS, RES_RELIEF
from core import geo, grid

SKADI = "https://elevation-tiles-prod.s3.amazonaws.com/skadi/{ns}/{tile}.hgt.gz"

def tile_name(lat, lon):
    ns = f"N{lat:02d}" if lat >= 0 else f"S{-lat:02d}"
    ew = f"E{lon:03d}" if lon >= 0 else f"W{-lon:03d}"
    return ns, ns + ew

def download_tile(lat, lon):
    ns, tile = tile_name(lat, lon)
    p = RASTERS / "srtm" / f"{tile}.hgt.gz"
    if p.exists():
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(SKADI.format(ns=ns, tile=tile), timeout=300)
    r.raise_for_status()
    tmp = p.with_name(p.name + "." + uuid.uuid4().hex[:8] + ".part")
    tmp.write_bytes(r.content)
    os.replace(tmp, p)
    return p

def read_hgt(path):
    z = np.frombuffer(gzip.decompress(path.read_bytes()), dtype=">i2").reshape(3601, 3601).astype(np.float32)
    z[z == -32768] = np.nan
    return z

def slope_aspect(z, dx, dy):
    zp = np.pad(z, 1, mode="edge")
    a, b, c = zp[:-2, :-2], zp[:-2, 1:-1], zp[:-2, 2:]
    d, _, f = zp[1:-1, :-2], zp[1:-1, 1:-1], zp[1:-1, 2:]
    g, h, i = zp[2:, :-2], zp[2:, 1:-1], zp[2:, 2:]
    dzdx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8 * dx)
    dzdy = ((g + 2 * h + i) - (a + 2 * b + c)) / (8 * dy)
    slope = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    aspect = (90 - np.degrees(np.arctan2(dzdy, -dzdx))) % 360
    aspect[slope < 0.5] = -1
    return slope.astype(np.float32), aspect.astype(np.float32)

@lru_cache(maxsize=2)
def _tile_arrays(lat, lon):
    z = read_hgt(download_tile(lat, lon))
    dx = 111320 * math.cos(math.radians(lat + 0.5)) / 3600
    dy = 110540 / 3600
    sl, asp = slope_aspect(z, dx, dy)
    return z, sl, asp

@lru_cache(maxsize=3)
def _tile_z(lat, lon):
    return read_hgt(download_tile(lat, lon))

def sample_relief(lons, lats):
    lons = np.asarray(lons, float)
    lats = np.asarray(lats, float)
    out = np.full((len(lons), 3), np.nan, np.float32)
    la0 = np.floor(lats).astype(int)
    lo0 = np.floor(lons).astype(int)
    order = np.lexsort((lo0, la0))
    for i in order:
        la, lo = int(la0[i]), int(lo0[i])
        z = _tile_z(la, lo)
        r = int(np.clip((la + 1 - lats[i]) * 3600, 0, 3600))
        c = int(np.clip((lons[i] - lo) * 3600, 0, 3600))
        rr = np.clip([r - 1, r, r + 1], 0, 3600)
        cc = np.clip([c - 1, c, c + 1], 0, 3600)
        p = z[np.ix_(rr, cc)]
        dx = 111320 * math.cos(math.radians(la + 0.5)) / 3600
        dy = 110540 / 3600
        dzdx = float((p[0, 2] + 2 * p[1, 2] + p[2, 2]) - (p[0, 0] + 2 * p[1, 0] + p[2, 0])) / (8 * dx)
        dzdy = float((p[2, 0] + 2 * p[2, 1] + p[2, 2]) - (p[0, 0] + 2 * p[0, 1] + p[0, 2])) / (8 * dy)
        sl = math.degrees(math.atan(math.hypot(dzdx, dzdy)))
        asp = (90 - math.degrees(math.atan2(dzdy, -dzdx))) % 360
        if sl < 0.5:
            asp = -1.0
        out[i] = z[r, c], sl, asp
    return out

def _reproj(src, dst, src_tr, dst_tr):
    reproject(source=src, destination=dst, src_transform=src_tr, dst_transform=dst_tr,
              src_crs="EPSG:4326", dst_crs="EPSG:4326", src_nodata=np.nan,
              dst_nodata=np.nan, resampling=Resampling.average)

def _overlap(c0, r0, tw, th, W, H):
    dc, dr = max(0, c0), max(0, r0)
    sc, sr = max(0, -c0), max(0, -r0)
    return dr, dc, sr, sc, min(th - sr, H - dr), min(tw - sc, W - dc)

def main(force=False):
    meta_path = RASTERS / "relief" / "meta.json"
    if meta_path.exists() and not force:
        print("Рельеф уже готов, пропуск")
        return
    region = shape(geo.load_region()["geometry"])
    b = region.bounds
    tr, W, H, bb = grid.grid_for(b, RES_RELIEF)
    elev = np.full((H, W), np.nan, np.float32)
    slope = np.full((H, W), np.nan, np.float32)
    asum = np.zeros((H, W), np.float32)
    acos = np.zeros((H, W), np.float32)
    acnt = np.zeros((H, W), np.float32)
    tiles = [(la, lo) for la in range(math.floor(b[1]), math.floor(b[3]) + 1)
             for lo in range(math.floor(b[0]), math.floor(b[2]) + 1)
             if box(lo, la, lo + 1, la + 1).intersects(region)]
    print(f"Тайлов SRTM: {len(tiles)}")
    with ThreadPoolExecutor(max_workers=6) as ex:
        pending = {}

        def submit(i):
            if 0 <= i < len(tiles) and i not in pending:
                pending[i] = ex.submit(download_tile, *tiles[i])

        for i in range(min(8, len(tiles))):
            submit(i)
        for n, (la, lo) in enumerate(tiles):
            submit(n)
            pending[n].result()
            submit(n + 8)
            z, sl, asp = _tile_arrays(la, lo)
            src_tr = from_origin(lo, la + 1, 1 / 3600, 1 / 3600)
            t_tr, tw, th, _ = grid.grid_for((lo, la, lo + 1, la + 1), RES_RELIEF)
            c0 = int(round((t_tr.c - tr.c) / RES_RELIEF))
            r0 = int(round((tr.f - t_tr.f) / RES_RELIEF))
            dr, dc, sr, sc, hh, ww = _overlap(c0, r0, tw, th, W, H)
            if hh <= 0 or ww <= 0:
                continue
            for src, dst in ((z, elev), (sl, slope)):
                tmp = np.full((th, tw), np.nan, np.float32)
                _reproj(src, tmp, src_tr, t_tr)
                dst[dr:dr + hh, dc:dc + ww] = tmp[sr:sr + hh, sc:sc + ww]
            valid = asp >= 0
            for src, dst in ((np.where(valid, np.sin(np.radians(asp)), 0).astype(np.float32), asum),
                             (np.where(valid, np.cos(np.radians(asp)), 0).astype(np.float32), acos),
                             (valid.astype(np.float32), acnt)):
                tmp = np.full((th, tw), np.nan, np.float32)
                _reproj(src, tmp, src_tr, t_tr)
                dst[dr:dr + hh, dc:dc + ww] += np.nan_to_num(tmp[sr:sr + hh, sc:sc + ww])
            if n % 20 == 0:
                print(f"  {n + 1}/{len(tiles)}")
    aspect = np.degrees(np.arctan2(asum, acos)) % 360
    aspect[acnt < 0.05] = -1
    outside = geometry_mask([region], out_shape=(H, W), transform=tr, invert=False)
    for a in (elev, slope, aspect):
        a[outside] = np.nan
    arrays = {"elev": elev, "slope": slope, "aspect": aspect}
    meta = {"legends": {}, "vars": {v: {} for v in arrays}}
    for v, a in arrays.items():
        d = RASTERS / "relief" / v
        d.mkdir(parents=True, exist_ok=True)
        grid.write_tif(d / "region.tif", np.nan_to_num(a, nan=grid.NODATA), tr)
        o_tr, ow, oh, ob = grid.grid_for(bb, 0.01)
        ov = grid.resample(a, tr, o_tr, (oh, ow), method="average")
        meta["legends"][v] = grid.save_png(ov, v, d / "region.png")
        meta["vars"][v]["region"] = {"bounds": list(ob)}
    for f in geo.load_districts():
        i = f["properties"]["id"]
        g = shape(f["geometry"])
        d_tr, dw, dh, db = grid.grid_for(g.bounds, RES_RELIEF)
        c0 = int(round((d_tr.c - tr.c) / RES_RELIEF))
        r0 = int(round((tr.f - d_tr.f) / RES_RELIEF))
        dr, dc, sr, sc, hh, ww = _overlap(c0, r0, dw, dh, W, H)
        if hh <= 0 or ww <= 0:
            continue
        sub_tr = from_origin(tr.c + dc * RES_RELIEF, tr.f - dr * RES_RELIEF, RES_RELIEF, RES_RELIEF)
        outside = geometry_mask([g], out_shape=(hh, ww), transform=sub_tr, invert=False)
        for v, a in arrays.items():
            part = a[dr:dr + hh, dc:dc + ww].copy()
            part[outside] = np.nan
            d = RASTERS / "relief" / v
            grid.write_tif(d / f"{i}.tif", np.nan_to_num(part, nan=grid.NODATA), sub_tr)
            grid.save_png(part, v, d / f"{i}.png")
            meta["vars"][v][str(i)] = {"bounds": [tr.c + dc * RES_RELIEF, tr.f - (dr + hh) * RES_RELIEF,
                                                  tr.c + (dc + ww) * RES_RELIEF, tr.f - dr * RES_RELIEF]}
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print("Рельеф готов")

if __name__ == "__main__":
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    _t = time.time()
    main(ap.parse_args().force)
    print(f"Время: {time.time() - _t:.0f} с")
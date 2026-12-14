import time
import numpy as np
import xarray as xr
from core.config import CLIMATE

FWI_DIR = CLIMATE / "fwi"
RAW_DIR = FWI_DIR / "raw"
CUBE_PATH = FWI_DIR / "cube.npz"
VAR_MAP = {"fwinx": "fwi", "ffmcode": "ffmc", "dufmcode": "dmc", "drtcode": "dc",
           "infsinx": "isi", "fbupinx": "bui", "fdsrte": "dsr"}
FWI_VARS = ["fwi", "ffmc", "dmc", "dc", "isi", "bui", "dsr"]
FWI_FEATURES = ["fwi", "ffmc", "dmc", "dc", "isi", "bui",
                "fwi_max7", "fwi_max30", "fwi_mean30", "ffmc_mean7"]


def _fill_nan(out):
    for v in FWI_VARS:
        a = out[v]
        bad = ~np.isfinite(a)
        if not bad.any():
            continue
        good = np.where(bad, 0.0, a)
        cnt = (~bad).sum(axis=0)
        mean = good.sum(axis=0) / np.maximum(cnt, 1)
        r, c = np.where(bad)
        a[r, c] = mean[c]


def load_cube():
    with np.load(CUBE_PATH, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def build_cube(force=False):
    files = sorted(RAW_DIR.rglob("*.nc"))
    if not files:
        raise RuntimeError(f"Нет raw-файлов в {RAW_DIR}: python -m ml.download_fwi --start 2015 --end 2025")
    if CUBE_PATH.exists() and not force:
        mt = CUBE_PATH.stat().st_mtime
        if all(mt > f.stat().st_mtime for f in files):
            return load_cube()
    t0 = time.time()
    parts = []
    for f in files:
        d = xr.open_dataset(f)
        d = d.rename({k: v for k, v in VAR_MAP.items() if k in d.data_vars})
        missing = [v for v in FWI_VARS if v not in d.data_vars]
        if missing:
            raise RuntimeError(f"{f.name}: нет переменных {missing}")
        d = d[FWI_VARS].drop_vars("surface", errors="ignore")
        d = d.sortby("latitude").sortby("longitude")
        parts.append(d)
    d = xr.concat(parts, dim="valid_time").sortby("valid_time")
    _, ui = np.unique(d["valid_time"].values, return_index=True)
    d = d.isel(valid_time=np.sort(ui))
    dates = d["valid_time"].values.astype("datetime64[D]").astype("U10")
    out = {"dates": dates,
           "lats": d["latitude"].values.astype(float),
           "lons": d["longitude"].values.astype(float)}
    for v in FWI_VARS:
        out[v] = d[v].values.astype(np.float32).reshape(len(dates), -1)
    _fill_nan(out)
    dd = dates.astype("datetime64[D]")
    gaps = int((np.diff(dd) != np.timedelta64(1, "D")).sum())
    if gaps:
        print(f"ВНИМАНИЕ: разрывов в датах {gaps} — докачай недостающие годы")
    FWI_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CUBE_PATH, **out)
    print(f"FWI-куб: {dates[0]}..{dates[-1]}, дней {len(dates)}, "
          f"ячеек {out['lats'].size * out['lons'].size}, {time.time() - t0:.0f} с")
    return out


def _interp_weights(lats, lons, xs, ys):
    def axis(g, v):
        n = len(g)
        v = np.asarray(v, float)
        if n == 1:
            z = np.zeros(len(v), int)
            return z, z, np.zeros(len(v)), np.ones(len(v))
        step = float(g[1]) - float(g[0])
        pos = (v - float(g[0])) / step
        i0 = np.clip(np.floor(pos).astype(int), 0, n - 2)
        t = pos - i0
        return i0, i0 + 1, 1.0 - t, t
    i0, i1, w0, w1 = axis(lats, ys)
    j0, j1, u0, u1 = axis(lons, xs)
    nlo = len(lons)
    idx = np.stack([i0 * nlo + j0, i0 * nlo + j1, i1 * nlo + j0, i1 * nlo + j1], axis=1)
    w = np.stack([w0 * u0, w0 * u1, w1 * u0, w1 * u1], axis=1)
    return idx, w


def _daily_feats(cube, i):
    j = i - 1
    lo7, lo30 = max(0, j - 6), max(0, j - 29)
    out = {v: cube[v][j] for v in ("fwi", "ffmc", "dmc", "dc", "isi", "bui")}
    fwi, ffmc = cube["fwi"], cube["ffmc"]
    out["fwi_max7"] = fwi[lo7:j + 1].max(0)
    out["fwi_max30"] = fwi[lo30:j + 1].max(0)
    out["fwi_mean30"] = fwi[lo30:j + 1].mean(0)
    out["ffmc_mean7"] = ffmc[lo7:j + 1].mean(0)
    return out


def aggregates_at_points(cube, xs, ys, base_dates):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    base_dates = np.asarray(base_dates, dtype="U10")
    idx = {str(d): i for i, d in enumerate(cube["dates"])}
    uniq = np.unique(base_dates)
    missing = [d for d in uniq if d not in idx or idx[d] < 1]
    if missing:
        raise RuntimeError(f"FWI-куб не покрывает даты {missing[:5]} (всего {len(missing)}). "
                           f"Докачай годы: python -m ml.download_fwi --start 2015 --end 2025")
    ii, ww = _interp_weights(cube["lats"], cube["lons"], xs, ys)
    groups = [np.where(base_dates == d)[0] for d in uniq]
    out = {k: np.empty(len(xs), np.float32) for k in FWI_FEATURES}
    for n, d in enumerate(uniq):
        feats = _daily_feats(cube, idx[d])
        sel = groups[n]
        isel, wsel = ii[sel], ww[sel]
        for k in FWI_FEATURES:
            out[k][sel] = (feats[k][isel] * wsel).sum(axis=1)
        if (n + 1) % 500 == 0:
            print(f"    FWI {n + 1}/{len(uniq)}", flush=True)
    return out


def main():
    cube = build_cube()
    print("Переменные:", FWI_VARS)
    print("Признаки:", FWI_FEATURES)
    dates = set(cube["dates"])
    i = int(np.where(cube["dates"] == "2016-07-15")[0][0]) if "2016-07-15" in dates else len(cube["dates"]) // 2
    f = _daily_feats(cube, i)
    print(f"Контроль {cube['dates'][i]}: fwi mean={f['fwi'].mean():.2f} max={f['fwi'].max():.2f}, "
          f"ffmc mean={f['ffmc'].mean():.2f}, dc mean={f['dc'].mean():.2f}")


if __name__ == "__main__":
    main()
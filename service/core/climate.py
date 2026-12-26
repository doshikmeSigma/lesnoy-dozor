import datetime as dt
import json
import math
import os
import time
import numpy as np
import requests
from core.config import CLIMATE, CUBE_STEP, CUBE_START, CUBE_VARS, AGG_KEYS, RES_DAILY, WEATHER
from core import grid
from concurrent.futures import ThreadPoolExecutor, as_completed

POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/regional"
POWER_PARAMS = {"tmean": "T2M", "tmax": "T2M_MAX", "precip": "PRECTOTCORR",
                "wind_max": "WS10M_MAX", "wind_mean": "WS10M"}


def cube_xy(cube):
    lo, la = np.meshgrid(cube["lons"], cube["lats"])
    return np.column_stack([lo.ravel(), la.ravel()])


def _fmt(ds):
    return f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}"


def _blocks(bounds, max_side=8.0, min_side=2.0):
    w, s, e, n = bounds
    if e - w < min_side:
        e = w + min_side
    if n - s < min_side:
        n = s + min_side
    nx = max(1, int(math.ceil((e - w) / max_side)))
    ny = max(1, int(math.ceil((n - s) / max_side)))
    xs = np.linspace(w, e, nx + 1)
    ys = np.linspace(s, n, ny + 1)
    return [(float(xs[i]), float(ys[j]), float(xs[i + 1]), float(ys[j + 1]))
            for i in range(nx) for j in range(ny)]


def _power_raw(param, bounds, start, end):
    d = CLIMATE / "power"
    d.mkdir(parents=True, exist_ok=True)
    key = f"{param}_{start}_{end}_{bounds[0]:.2f}_{bounds[1]:.2f}_{bounds[2]:.2f}_{bounds[3]:.2f}"
    p = d / f"{key}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    q = {"latitude-min": bounds[1], "latitude-max": bounds[3],
         "longitude-min": bounds[0], "longitude-max": bounds[2],
         "parameters": param, "community": "RE",
         "start": start.replace("-", ""), "end": end.replace("-", ""),
         "format": "JSON", "time-standard": "UTC"}
    last = None
    for attempt in range(5):
        try:
            r = requests.get(POWER_URL, params=q, timeout=900)
        except requests.RequestException as e:
            last = str(e)
            time.sleep(15 * (attempt + 1))
            continue
        if r.status_code == 200:
            data = r.json()
            p.write_text(json.dumps(data), encoding="utf-8")
            return data
        last = f"HTTP {r.status_code}: {r.text[:300]}"
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(30 * (attempt + 1))
            continue
        raise RuntimeError(f"NASA POWER: {last}")
    raise RuntimeError(f"NASA POWER недоступен: {last}")


def _power_features(data):
    out = []
    for f in data.get("features") or []:
        c = (f.get("geometry") or {}).get("coordinates") or []
        if len(c) < 2:
            continue
        props = (f.get("properties") or {}).get("parameter") or {}
        out.append((float(c[1]), float(c[0]), props))
    return out


def _fill_nan(d):
    for v in CUBE_VARS:
        a = d[v]
        bad = ~np.isfinite(a)
        if not bad.any():
            continue
        good = np.where(bad, 0.0, a)
        cnt = (~bad).sum(axis=0)
        mean = good.sum(axis=0) / np.maximum(cnt, 1)
        r, c = np.where(bad)
        a[r, c] = mean[c]


def _date_axis(start, end):
    n = int((np.datetime64(end, "D") - np.datetime64(start, "D")).astype(int)) + 1
    return np.array([str(np.datetime64(start, "D") + np.timedelta64(i, "D")) for i in range(n)], dtype="U10")


def _fill_block(arr, feats, param, li, oi, nlo, di):
    for la, lo, props in feats:
        i = li.get(round(la, 4))
        j = oi.get(round(lo, 4))
        if i is None or j is None:
            continue
        series = props.get(param) or {}
        ks = sorted(series)
        if not ks:
            continue
        i0 = di.get(_fmt(ks[0]))
        i1 = di.get(_fmt(ks[-1]))
        if i0 is None or i1 is None or i1 - i0 + 1 != len(ks):
            continue
        vals = np.array([series[k] for k in ks], np.float32)
        vals[vals <= -990] = np.nan
        arr[i0:i1 + 1, i * nlo + j] = vals


def _chunks(start, end, max_days=365):
    s = np.datetime64(start, "D")
    e = np.datetime64(end, "D")
    out = []
    while s <= e:
        t = min(s + np.timedelta64(max_days - 1, "D"), e)
        out.append((str(s), str(t)))
        s = t + np.timedelta64(1, "D")
    return out


def build_cube(start=CUBE_START, end=None, step=CUBE_STEP, workers=8):
    from core.geo import load_region
    from shapely.geometry import shape
    t0 = time.time()
    end = end or dt.date.today().isoformat()
    b = shape(load_region()["geometry"]).bounds
    bounds = (math.floor(b[0] / step) * step, math.floor(b[1] / step) * step,
              math.ceil(b[2] / step) * step, math.ceil(b[3] / step) * step)
    blocks = _blocks(bounds)
    chunks = _chunks(start, end)
    print(f"Сетка: {bounds}, блоков: {len(blocks)}, периодов: {len(chunks)}, "
          f"запросов: {len(blocks) * len(chunks) * len(CUBE_VARS)}")
    coords = set()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_power_raw, POWER_PARAMS["tmean"], bl, *chunks[0]) for bl in blocks]
        for k, f in enumerate(as_completed(futs)):
            for la, lo, _ in _power_features(f.result()):
                coords.add((round(la, 4), round(lo, 4)))
            print(f"  карта ячеек {k + 1}/{len(blocks)} ({time.time() - t0:.0f} с)")
    if not coords:
        raise RuntimeError("NASA POWER вернул пустой ответ, запусти --probe")
    lats = np.array(sorted({c[0] for c in coords}))
    lons = np.array(sorted({c[1] for c in coords}))
    li = {round(float(v), 4): i for i, v in enumerate(lats)}
    oi = {round(float(v), 4): i for i, v in enumerate(lons)}
    dates = _date_axis(start, end)
    di = {d: i for i, d in enumerate(dates)}
    P = len(lats) * len(lons)
    arr = np.full((len(dates), P, len(CUBE_VARS)), np.nan, np.float32)
    print(f"Ячеек: {P}, дней: {len(dates)}")
    CLIMATE.mkdir(parents=True, exist_ok=True)
    jobs = [(bi, ci, vi) for bi in range(len(blocks))
            for ci in range(len(chunks)) for vi in range(len(CUBE_VARS))]
    done = 0
    for g in range(0, len(jobs), 32):
        batch = jobs[g:g + 32]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            fm = {}
            for bi, ci, vi in batch:
                v = CUBE_VARS[vi]
                fm[ex.submit(_power_raw, POWER_PARAMS[v], blocks[bi], *chunks[ci])] = (bi, ci, vi)
            for f in as_completed(fm):
                bi, ci, vi = fm[f]
                v = CUBE_VARS[vi]
                _fill_block(arr[:, :, vi], _power_features(f.result()),
                            POWER_PARAMS[v], li, oi, len(lons), di)
                done += 1
                if done % 20 == 0 or done == len(jobs):
                    print(f"  {done}/{len(jobs)} ({time.time() - t0:.0f} с)")
        np.savez(CLIMATE / "cube_partial.npz", dates=dates, lats=lats, lons=lons,
                 **{v: arr[:, :, k] for k, v in enumerate(CUBE_VARS)})
    out = {"dates": dates, "lats": lats, "lons": lons}
    for k, v in enumerate(CUBE_VARS):
        out[v] = arr[:, :, k]
    _fill_nan(out)
    np.savez_compressed(CLIMATE / "cube.npz", **out)
    print(f"Куб сохранён за {time.time() - t0:.0f} с")
    return out


def cube_from_csv(csv_path):
    import pandas as pd
    df = pd.read_csv(csv_path, parse_dates=["time"])
    lats = np.sort(df.point_lat.unique())
    lons = np.sort(df.point_lon.unique())
    dates = np.array(sorted(df.time.dt.strftime("%Y-%m-%d").unique()), dtype="U10")
    di = {d: i for i, d in enumerate(dates)}
    pi = {(la, lo): j for j, (la, lo) in enumerate((x, y) for x in lats for y in lons)}
    out = {"dates": dates, "lats": lats, "lons": lons}
    arrs = {v: np.full((len(dates), len(pi)), np.nan, np.float32) for v in CUBE_VARS}
    for r in df.itertuples():
        i, j = di[r.time.strftime("%Y-%m-%d")], pi[(r.point_lat, r.point_lon)]
        arrs["tmean"][i, j] = r.temperature_2m_mean
        arrs["tmax"][i, j] = r.temperature_2m_mean + 6.0
        arrs["precip"][i, j] = r.precipitation_sum
        arrs["wind_mean"][i, j] = r.wind_speed_10m_mean
        arrs["wind_max"][i, j] = r.wind_speed_10m_mean * 1.8
    out.update(arrs)
    _fill_nan(out)
    CLIMATE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CLIMATE / "cube.npz", **out)
    return out


def load_cube():
    with np.load(CLIMATE / "cube.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def update_cube(days=40, workers=8):
    cube = load_cube()
    end = dt.date.today().isoformat()
    last = str(cube["dates"][-1])
    if last >= end:
        print("Куб уже актуален до", last)
        return cube
    start = str(np.datetime64(last, "D") - np.timedelta64(3, "D"))
    lats, lons = cube["lats"], cube["lons"]
    bounds = (float(lons[0]) - 0.3, float(lats[0]) - 0.3,
              float(lons[-1]) + 0.3, float(lats[-1]) + 0.3)
    li = {round(float(v), 4): i for i, v in enumerate(lats)}
    oi = {round(float(v), 4): i for i, v in enumerate(lons)}
    dates = _date_axis(start, end)
    di = {d: i for i, d in enumerate(dates)}
    arr = np.full((len(dates), len(lats) * len(lons), len(CUBE_VARS)), np.nan, np.float32)
    blocks = _blocks(bounds)
    chunks = _chunks(start, end)
    jobs = [(bi, ci, vi) for bi in range(len(blocks))
            for ci in range(len(chunks)) for vi in range(len(CUBE_VARS))]
    print(f"Добираем {start}..{end}: запросов {len(jobs)}")
    done = 0
    for g in range(0, len(jobs), 32):
        batch = jobs[g:g + 32]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            fm = {}
            for bi, ci, vi in batch:
                v = CUBE_VARS[vi]
                fm[ex.submit(_power_raw, POWER_PARAMS[v], blocks[bi], *chunks[ci])] = vi
            for f in as_completed(fm):
                vi = fm[f]
                v = CUBE_VARS[vi]
                _fill_block(arr[:, :, vi], _power_features(f.result()),
                            POWER_PARAMS[v], li, oi, len(lons), di)
                done += 1
                if done % 20 == 0 or done == len(jobs):
                    print(f"  {done}/{len(jobs)}")
    old = {d: i for i, d in enumerate(cube["dates"])}
    keep = [i for d, i in old.items() if d < dates[0]]
    new = {"dates": np.concatenate([cube["dates"][keep], dates]), "lats": lats, "lons": lons}
    for k, v in enumerate(CUBE_VARS):
        new[v] = np.concatenate([cube[v][keep], arr[:, :, k]], axis=0)
    _fill_nan(new)
    np.savez_compressed(CLIMATE / "cube.tmp.npz", **new)
    (CLIMATE / "cube.tmp.npz").replace(CLIMATE / "cube.npz")
    return new


def _prepare(cube):
    if "_arr" not in cube:
        cube["_arr"] = np.stack([cube[v] for v in CUBE_VARS], axis=2).astype(np.float32)
        cube["_idx"] = {str(d): i for i, d in enumerate(cube["dates"])}
        d = cube["dates"].astype("datetime64[D]")
        cube["_contig"] = bool(len(d) > 1 and np.all(np.diff(d) == np.timedelta64(1, "D")))
    return cube["_arr"], cube["_idx"], cube["_contig"]


def _window(cube, end_date, forecast=None):
    arr, idx, contig = _prepare(cube)
    end = str(np.datetime64(str(end_date), "D"))
    i1 = idx.get(end)
    P = arr.shape[1]
    if contig and i1 is not None and i1 >= 29 and not forecast:
        return arr[i1 - 29:i1 + 1].copy()
    days = [str(np.datetime64(end, "D") - np.timedelta64(29 - k, "D")) for k in range(30)]
    W = np.full((30, P, len(CUBE_VARS)), np.nan, np.float32)
    last = None
    for k, ds in enumerate(days):
        if ds in idx:
            last = arr[idx[ds]]
            W[k] = last
        elif forecast and ds in forecast:
            W[k] = np.stack([forecast[ds][v] for v in CUBE_VARS], axis=1)
        elif last is not None:
            W[k] = last
    if np.isnan(W).all():
        raise RuntimeError("Нет климатических данных для окна")
    for k in range(30):
        if np.isnan(W[k]).any():
            W[k] = np.nan_to_num(W[k], nan=0.0)
    return W

ANOM_MAP = {"t7_anom": "t7", "t30_anom": "t30", "p28_anom": "p28", "dry_days_anom": "dry_days"}
_BASE_AGG = ["dry_days", "p7", "p14", "p21", "p28", "t7", "t14", "t30", "hot_days",
             "wind_max", "wind_mean", "wind_min"]
_CLIM_CACHE = None

def _doy(end_date):
    d = np.datetime64(str(end_date), "D")
    return int((d - d.astype("datetime64[Y]")).astype(int)) + 1

def _climatology(cube):
    global _CLIM_CACHE
    if _CLIM_CACHE is not None:
        return _CLIM_CACHE
    path = CLIMATE / "climatology.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            _CLIM_CACHE = {k: z[k] for k in z.files}
        return _CLIM_CACHE
    P = cube["tmean"].shape[1]
    acc = {k: np.zeros((367, P), np.float64) for k in _BASE_AGG}
    cnt = np.zeros(367, np.float64)
    for d in cube["dates"]:
        ds = str(d)
        if int(ds[:4]) > 2023:
            continue
        doy = _doy(ds)
        agg = aggregates(cube, ds, anom=False)
        for k in _BASE_AGG:
            acc[k][doy] += agg[k]
        cnt[doy] += 1
    clim = {k: (acc[k] / np.maximum(cnt[:, None], 1.0)).astype(np.float32) for k in _BASE_AGG}
    CLIMATE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **clim)
    _CLIM_CACHE = clim
    return clim

def aggregates(cube, end_date, forecast=None, horizon_days=0, noise_rng=None, anom=True):
    W = _window(cube, end_date, forecast)
    if noise_rng is not None and horizon_days > 0:
        h = horizon_days
        W[-h:, :, 0] += noise_rng.normal(0, 1.0 + 0.6 * h, (h, W.shape[1]))
        W[-h:, :, 1] += noise_rng.normal(0, 1.0 + 0.6 * h, (h, W.shape[1]))
        W[-h:, :, 2] *= noise_rng.lognormal(0, 0.4 + 0.15 * h, (h, W.shape[1]))
        W[-h:, :, 3] *= noise_rng.lognormal(0, 0.2 + 0.08 * h, (h, W.shape[1]))
        W[-h:, :, 4] *= noise_rng.lognormal(0, 0.2 + 0.08 * h, (h, W.shape[1]))
    tmean, tmax, precip, wmax, wmean = (W[:, :, i] for i in range(5))
    dry = precip < 0.5
    streak = np.zeros(W.shape[1], np.float32)
    active = np.ones(W.shape[1], bool)
    for i in range(29, -1, -1):
        active &= dry[i]
        streak += active
    wm = np.clip(wmax[-1], 0, None)
    wa = np.clip(wmean[-1], 0, None)
    out = {"dry_days": streak,
           "p7": precip[-7:].sum(0), "p14": precip[-14:].sum(0),
           "p21": precip[-21:].sum(0), "p28": precip.sum(0),
           "t7": tmean[-7:].sum(0), "t14": tmean[-14:].sum(0), "t30": tmean.sum(0),
           "hot_days": (tmax >= 30).sum(0).astype(np.float32),
           "wind_max": wm, "wind_mean": wa,
           "wind_min": np.clip(2 * wa - wm, 0, None)}
    if anom:
        clim = _climatology(cube)
        doy = _doy(end_date)
        for ak, bk in ANOM_MAP.items():
            out[ak] = (out[bk] - clim[bk][doy]).astype(np.float32)
    return out


def _interp_weights(lats, lons, xs, ys):
    def axis(grid_axis, v):
        n = len(grid_axis)
        v = np.asarray(v, float)
        if n == 1:
            z = np.zeros(len(v), int)
            return z, z, np.zeros(len(v)), np.ones(len(v))
        step = float(grid_axis[1]) - float(grid_axis[0])
        pos = (v - float(grid_axis[0])) / step
        i0 = np.clip(np.floor(pos).astype(int), 0, n - 2)
        t = pos - i0
        return i0, i0 + 1, 1.0 - t, t
    i0, i1, w0, w1 = axis(lats, ys)
    j0, j1, u0, u1 = axis(lons, xs)
    nlo = len(lons)
    idx = np.stack([i0 * nlo + j0, i0 * nlo + j1, i1 * nlo + j0, i1 * nlo + j1], axis=1)
    w = np.stack([w0 * u0, w0 * u1, w1 * u0, w1 * u1], axis=1)
    return idx, w


def aggregates_at_points(cube, xs, ys, end_dates, horizon_days=0, noise=False):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    end_dates = np.asarray(end_dates, dtype="U10")
    out = {k: np.empty(len(xs), np.float32) for k in AGG_KEYS}
    rng = np.random.default_rng(42) if noise else None
    idx, w = _interp_weights(cube["lats"], cube["lons"], xs, ys)
    uniq = np.unique(end_dates)
    groups = [np.where(end_dates == d)[0] for d in uniq]
    for n, d in enumerate(uniq):
        agg = aggregates(cube, d, horizon_days=horizon_days, noise_rng=rng)
        sel = groups[n]
        ii, ww = idx[sel], w[sel]
        for k in AGG_KEYS:
            out[k][sel] = (agg[k][ii] * ww).sum(axis=1)
        if n % 1000 == 0:
            print(f"    климат {n + 1}/{len(uniq)}")
    return out


def aggregates_on_grid(cube, transform, shape, end_date, forecast=None, agg=None, workers=None):
    if agg is None:
        agg = aggregates(cube, end_date, forecast)
    h, w = shape
    out = {k: np.empty((h, w), np.float32) for k in AGG_KEYS}
    xs = transform.c + (np.arange(w) + 0.5) * transform.a
    nw = workers or min(os.cpu_count() or 1, 16)
    bounds = [(r0, min(h, r0 + 256)) for r0 in range(0, h, 256)]

    def work(rb):
        r0, r1 = rb
        ys = transform.f + (np.arange(r0, r1) + 0.5) * transform.e
        gx, gy = np.meshgrid(xs, ys)
        idx, wts = _interp_weights(cube["lats"], cube["lons"], gx.ravel(), gy.ravel())
        for k in AGG_KEYS:
            out[k][r0:r1] = (agg[k][idx] * wts).sum(axis=1).reshape(r1 - r0, w)

    if nw > 1 and len(bounds) > 1:
        with ThreadPoolExecutor(max_workers=nw) as ex:
            list(ex.map(work, bounds))
    else:
        for rb in bounds:
            work(rb)
    return out


def aggregate_rasters(cube, transform, shape, end_date, forecast=None):
    return aggregates_on_grid(cube, transform, shape, end_date, forecast)


def forecast_daily_from_weather(cube, district_ids):
    meta = json.loads((WEATHER / "latest.json").read_text(encoding="utf-8"))
    xy = cube_xy(cube)
    out = {}
    for k, day in enumerate(meta["dates"]):
        vals = np.zeros((len(xy), len(CUBE_VARS)), np.float32)
        used = 0
        for d in district_ids:
            info = meta["districts"].get(str(d))
            if not info:
                continue
            b = info["bounds"]
            m = (xy[:, 0] >= b[0]) & (xy[:, 0] <= b[2]) & (xy[:, 1] >= b[1]) & (xy[:, 1] <= b[3])
            if not m.any():
                continue
            s = grid.sample_tif(WEATHER / info["tif"], xy[m, 0], xy[m, 1])
            vals[m] = s[:, k * 5:(k + 1) * 5]
            used += int(m.sum())
        if used:
            out[day] = {v: vals[:, i] for i, v in enumerate(CUBE_VARS)}
    return out


def daily_rasters(cube, n_days=30):
    from core.geo import load_region
    from shapely.geometry import shape
    b = shape(load_region()["geometry"]).bounds
    transform, w, h, bb = grid.grid_for(b, RES_DAILY)
    xy = cube_xy(cube)
    dates = cube["dates"][-n_days:]
    out_dir = CLIMATE / "daily"
    out_dir.mkdir(parents=True, exist_ok=True)
    for d in dates:
        i = int(np.where(cube["dates"] == d)[0][0])
        dd = out_dir / str(d)
        dd.mkdir(exist_ok=True)
        for v in CUBE_VARS:
            arr = grid.idw(xy, cube[v][i], transform, (h, w))
            grid.write_tif(dd / f"{v}.tif", arr, transform)
    meta = {"dates": [str(d) for d in dates], "vars": CUBE_VARS, "bounds": list(bb), "res": RES_DAILY}
    (CLIMATE / "daily_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return meta
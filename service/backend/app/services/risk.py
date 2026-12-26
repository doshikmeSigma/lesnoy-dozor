import datetime as dt
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import joblib
from shapely.geometry import shape, Point
from core.config import RISK, ARTIFACTS, FEATURES, RASTERS
from core import geo, grid, climate
from core.calendar import cal_features, CAL_FEATURES
from ml.features_hist import HistIndex, HIST_FEATURES

_LOCAL = {}
_WORKERS = max(1, min(int(os.getenv("LD_RISK_WORKERS", "0")) or (os.cpu_count() or 4), 32))
_CHUNK = 200_000


def write_job(jid, obj):
    p = RISK / "jobs" / f"{jid}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def _set_threads(m, n):
    targets = [getattr(m, "estimator", None)]
    targets += [getattr(c, "estimator", None) for c in getattr(m, "calibrated_classifiers_", [])]
    for e in targets:
        e = getattr(e, "estimator", e)
        if e is not None and hasattr(e, "set_params"):
            try:
                e.set_params(thread_count=n)
            except Exception:
                pass
    return m


def _local_model(horizon, kind):
    key = (horizon, kind)
    if key not in _LOCAL:
        _LOCAL[key] = _set_threads(joblib.load(ARTIFACTS / f"model_{horizon}_{kind}.joblib"), _WORKERS)
    return _LOCAL[key]


def build_static(f, tr, shape_hw, res, tick=None):
    did = f["properties"]["id"]
    cache = RISK / "static" / f"{did}_{res}_{len(FEATURES)}.npz"
    if cache.exists():
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}

    def step(label, frac):
        if tick:
            tick(label, frac)

    g = shape(f["geometry"])
    h, w = shape_hw
    out = {}
    step("населённые пункты", 0.02)
    sf = geo.load_layer("settlements", [did])["features"] or geo.load_layer("settlements")["features"]
    pts = [Point(*ft["geometry"]["coordinates"]) for ft in sf if ft["geometry"]["type"] == "Point"]
    pops = [ft["properties"].get("population", 100) for ft in sf if ft["geometry"]["type"] == "Point"]
    radii = [ft["properties"].get("radius_km", 0.3) * 1000 for ft in sf if ft["geometry"]["type"] == "Point"]
    smask = grid.rasterize_geoms(pts, tr, shape_hw)
    pop_grid = grid.rasterize_geoms(pts, tr, shape_hw, values=pops)
    rad_grid = grid.rasterize_geoms(pts, tr, shape_hw, values=radii)
    out["dist_settl"] = np.clip(grid.edt_meters(smask, tr) - grid.nearest_values(smask, rad_grid), 0, None) / 1000
    out["pop_near"] = grid.nearest_values(smask, pop_grid)
    step("расстояния до НП", 0.12)
    names_ru = {"roads": "дороги", "water": "гидрография", "power": "ЛЭП", "rail": "ж/д", "forest": "лес"}
    loop = [("dist_road", "roads"), ("dist_water", "water"), ("dist_power", "power"),
            ("dist_rail", "rail"), ("dist_forest", "forest")]
    for i, (key, name) in enumerate(loop):
        step(names_ru[name], 0.15 + 0.55 * i / len(loop))
        feats = geo.load_layer(name, [did])["features"]
        if not feats:
            out[key] = np.full(shape_hw, np.nan, np.float32)
            continue
        geoms = [shape(ft["geometry"]) for ft in feats if ft.get("geometry")]
        out[key] = grid.edt_meters(grid.rasterize_geoms(geoms, tr, shape_hw), tr)
    step("рельеф", 0.72)
    for key, var in [("elev", "elev"), ("slope", "slope"), ("aspect", "aspect")]:
        src, str_ = grid.read_tif(RASTERS / "relief" / var / "region.tif")
        out[key] = grid.resample(src, str_, tr, shape_hw)
    step("landcover", 0.8)
    for key, var in [("lc_forest_frac_1km", "forest"), ("lc_grass_frac_1km", "grass"),
                     ("lc_wetland_frac_1km", "wetland"),
                     ("lc_forest_frac_3km", "forest_3km"), ("lc_grass_frac_3km", "grass_3km"),
                     ("lc_wetland_frac_3km", "wetland_3km"),
                     ("lc_forest_frac_5km", "forest_5km"), ("lc_grass_frac_5km", "grass_5km"),
                     ("lc_wetland_frac_5km", "wetland_5km")]:
        src, str_ = grid.read_tif(RASTERS / "landcover" / f"{var}.tif")
        out[key] = grid.resample(src, str_, tr, shape_hw)
    step("природная зона", 0.82)
    lat = tr.f + (np.arange(h) + 0.5) * tr.e
    latg = np.repeat(lat[:, None], w, axis=1)
    out["zone"] = np.where(latg > 60, 3, np.where(out["elev"] > 1200, 4,
                           np.where(latg < 54.5, 1, 2))).astype(np.float32)
    step("маска района", 0.86)
    for k in out:
        out[k] = grid.mask_by_geom(out[k], tr, g)
        out[k][out[k] == grid.NODATA] = np.nan
    step("сохранение кэша", 0.94)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)
    step("готово", 1.0)
    return out


def _gather_all(feat, rows, month):
    n = len(rows)
    p = len(FEATURES)
    X = np.empty((n, p), np.float32)
    X[:, 0] = month
    r, c = rows[:, 0], rows[:, 1]

    def fill(jk):
        j, k = jk
        X[:, j] = feat[k][r, c]

    with ThreadPoolExecutor(max_workers=_WORKERS) as ex:
        list(ex.map(fill, enumerate(FEATURES[1:], start=1)))
    return X


def _predict(model, X, rows, prob, tick):
    n = len(rows)
    done = 0
    for s in range(0, n, _CHUNK):
        e = min(n, s + _CHUNK)
        rc = rows[s:e]
        prob[rc[:, 0], rc[:, 1]] = model.predict_proba(X[s:e])[:, 1].astype(np.float32)
        done += e - s
        tick(done)


def _history(hist, did, res, base_date, tr, rows, shape_hw):
    h, w = shape_hw
    cache = RISK / "hist" / f"{did}_{res}_{base_date}_{len(FEATURES)}.npz"
    if cache.exists():
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    hv = {k: np.full((h, w), np.nan, np.float32) for k in HIST_FEATURES}
    chunks = [rows[s:s + 200_000] for s in range(0, len(rows), 200_000)]

    def work(rc):
        r, c = rc[:, 0], rc[:, 1]
        lon = tr.c + (c + 0.5) * tr.a
        lat = tr.f + (r + 0.5) * tr.e
        xv, yv = geo.TO_LOCAL.transform(lon, lat)
        return rc, hist.at_grid(np.column_stack([xv, yv]), base_date)

    if chunks:
        with ThreadPoolExecutor(max_workers=min(_WORKERS, len(chunks))) as ex:
            for rc, hb in ex.map(work, chunks):
                r, c = rc[:, 0], rc[:, 1]
                for k in HIST_FEATURES:
                    hv[k][r, c] = hb[k]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **hv)
    for p in cache.parent.glob(f"{did}_{res}_*.npz"):
        if p != cache:
            p.unlink(missing_ok=True)
    return hv


def run_risk(jid, horizon, kind, district_ids, res, base_date=None, hindcast=False):
    kind = "cat"
    job = {"id": jid, "status": "running", "progress": 0, "stage": "Запуск", "horizon": horizon,
           "model": kind, "res": res, "districts": district_ids, "hindcast": bool(hindcast),
           "created": dt.datetime.now().isoformat(), "timings": {}}
    write_job(jid, job)
    t_job = time.perf_counter()
    try:
        if not (ARTIFACTS / f"model_{horizon}_{kind}.joblib").exists():
            raise RuntimeError("Модель не обучена: запустите python -m ml.s07_train")
        cube = climate.load_cube()
        if hindcast and base_date:
            base = dt.date.fromisoformat(base_date)
            end_date = base + dt.timedelta(days=horizon // 24)
            fc = None
            agg_pts = climate.aggregates(cube, end_date)
        else:
            end_date = dt.date.today() + dt.timedelta(days=horizon // 24)
            base = end_date - dt.timedelta(days=horizon // 24)
            fc = climate.forecast_daily_from_weather(cube, district_ids)
            agg_pts = climate.aggregates(cube, end_date, forecast=fc)
        base_date = str(base)
        job["base_date"] = base_date
        districts = {f["properties"]["id"]: f for f in geo.load_districts()}
        hist = HistIndex.load()
        hist.grid_ctx(base_date)
        outdir = RISK / "jobs" / jid
        outdir.mkdir(parents=True, exist_ok=True)
        result, legend = [], None
        N = len(district_ids)
        for n, did in enumerate(district_ids):
            f = districts[did]
            name = f["properties"].get("name", str(did))
            tr, w, h, b = grid.grid_for(shape(f["geometry"]).bounds, res)
            t = {}
            job["stage"] = f"Подготовка статики: {name}"
            job["progress"] = int(100 * n / N)
            write_job(jid, job)

            def tick(label, frac, n=n, name=name):
                job["stage"] = f"Статика: {name} · {label}"
                job["progress"] = int(100 * (n + 0.5 * frac) / N)
                write_job(jid, job)

            t0 = time.perf_counter()
            static = build_static(f, tr, (h, w), res, tick)
            t["static"] = time.perf_counter() - t0

            job["stage"] = f"Климат: {name}"
            job["progress"] = int(100 * (n + 0.5) / N)
            write_job(jid, job)
            t0 = time.perf_counter()
            agg = climate.aggregates_on_grid(cube, tr, (h, w), end_date, forecast=fc, agg=agg_pts, workers=_WORKERS)
            t["agg"] = time.perf_counter() - t0

            feat = {**static, **agg}
            valid = np.isfinite(static["elev"])
            rows = np.argwhere(valid)

            job["stage"] = f"История: {name}"
            job["progress"] = int(100 * (n + 0.55) / N)
            write_job(jid, job)
            t0 = time.perf_counter()
            hv = _history(hist, did, res, base_date, tr, rows, (h, w))
            t["hist"] = time.perf_counter() - t0
            feat.update(hv)
            cf = cal_features(end_date)
            for k in CAL_FEATURES:
                feat[k] = np.full((h, w), cf[k], np.float32)

            prob = np.full((h, w), np.nan, np.float32)
            job["stage"] = f"Прогноз: {name}"
            write_job(jid, job)
            total = max(1, len(rows))

            def ptick(done, n=n, name=name, total=total):
                job["stage"] = f"Прогноз: {name} · {int(100 * done / total)}%"
                job["progress"] = int(100 * (n + 0.65 + 0.35 * done / total) / N)
                write_job(jid, job)

            t0 = time.perf_counter()
            print(f"[risk] predict: CatBoost threads={_WORKERS}, rows={len(rows)}", flush=True)
            X = _gather_all(feat, rows, end_date.month)
            del feat, static, agg, hv
            step = max(1, -(-max(h, w) // 500))
            sel = (rows[:, 0] % step == 0) & (rows[:, 1] % step == 0)
            if not sel.any():
                sel[:] = True
            np.savez_compressed(outdir / f"{did}_feat.npz", X=X[sel], rc=rows[sel])
            model = _local_model(horizon, kind)
            _predict(model, X, rows, prob, ptick)
            del X
            t["predict"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            grid.write_tif(outdir / f"{did}.tif", np.nan_to_num(prob, nan=grid.NODATA), tr)
            legend = grid.save_png(prob, "risk", outdir / f"{did}.png", bounds=b)
            t["save"] = time.perf_counter() - t0
            t["total"] = sum(t.values())
            job["timings"][str(did)] = {k: round(v, 2) for k, v in t.items()}
            print(f"[risk] {name}: " + " ".join(f"{k} {v:.1f}s" for k, v in t.items()), flush=True)
            result.append({"id": did, "bounds": list(b), "png": f"{did}.png", "tif": f"{did}.tif"})
        job.update(status="done", progress=100, stage="Готово",
                   finished=dt.datetime.now().isoformat(),
                   result={"districts": result, "legend": legend,
                           "target_date": str(end_date), "base_date": base_date,
                           "horizon": horizon, "model": kind})
        job["timings"]["total"] = round(time.perf_counter() - t_job, 2)
    except Exception as e:
        job.update(status="error", error=f"Ошибка расчёта рисков: {e}")
    write_job(jid, job)
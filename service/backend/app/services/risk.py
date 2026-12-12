import datetime as dt
import json
import numpy as np
import requests
from shapely.geometry import shape, Point
from core.config import RISK, WEATHER, ARTIFACTS, FORECAST_URLS, FEATURES, AGG_KEYS, RASTERS
from core import geo, grid, climate
from ml.features_hist import HistIndex, HIST_FEATURES

_LOCAL = {}


def write_job(jid, obj):
    p = RISK / "jobs" / f"{jid}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def predict(horizon, kind, X):
    try:
        r = requests.post(FORECAST_URLS[horizon] + "/predict",
                          json={"model": kind, "features": X.tolist()}, timeout=600)
        r.raise_for_status()
        return np.asarray(r.json()["prob"], np.float32)
    except requests.RequestException:
        import joblib
        key = (horizon, kind)
        if key not in _LOCAL:
            _LOCAL[key] = joblib.load(ARTIFACTS / f"model_{horizon}_{kind}.joblib")
        return _LOCAL[key].predict_proba(X)[:, 1].astype(np.float32)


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
                     ("lc_wetland_frac_1km", "wetland")]:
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


def run_risk(jid, horizon, kind, district_ids, res):
    kind = "cat"
    job = {"id": jid, "status": "running", "progress": 0, "stage": "Запуск", "horizon": horizon,
           "model": kind, "res": res, "districts": district_ids,
           "created": dt.datetime.now().isoformat()}
    write_job(jid, job)
    try:
        if not (ARTIFACTS / f"model_{horizon}_{kind}.joblib").exists():
            raise RuntimeError("Модель не обучена: запустите python -m ml.s07_train")
        cube = climate.load_cube()
        end_date = dt.date.today() + dt.timedelta(days=horizon // 24)
        base_date = end_date - dt.timedelta(days=horizon // 24)
        fc = climate.forecast_daily_from_weather(cube, district_ids)
        agg_pts = climate.aggregates(cube, end_date, forecast=fc)
        xy = climate.cube_xy(cube)
        districts = {f["properties"]["id"]: f for f in geo.load_districts()}
        hist = HistIndex.load()
        outdir = RISK / "jobs" / jid
        outdir.mkdir(parents=True, exist_ok=True)
        result, legend = [], None
        for n, did in enumerate(district_ids):
            f = districts[did]
            name = f["properties"].get("name", str(did))
            tr, w, h, b = grid.grid_for(shape(f["geometry"]).bounds, res)
            job["stage"] = f"Подготовка статики: {name}"
            job["progress"] = int(50 * n / len(district_ids))
            write_job(jid, job)

            def tick(label, frac, n=n, name=name):
                job["stage"] = f"Статика: {name} · {label}"
                job["progress"] = int(50 * (n + frac) / len(district_ids))
                write_job(jid, job)

            static = build_static(f, tr, (h, w), res, tick)
            agg = {k: grid.idw(xy, agg_pts[k], tr, (h, w)) for k in AGG_KEYS}
            feat = {**static, **agg}
            valid = np.isfinite(static["elev"])
            rows = np.argwhere(valid)
            hv = {k: np.full((h, w), np.nan, np.float32) for k in HIST_FEATURES}
            for s in range(0, len(rows), 200_000):
                rc = rows[s:s + 200_000]
                r, c = rc[:, 0], rc[:, 1]
                lon = tr.c + (c + 0.5) * tr.a
                lat = tr.f + (r + 0.5) * tr.e
                xv, yv = geo.TO_LOCAL.transform(lon, lat)
                hb = hist.at_grid(np.column_stack([xv, yv]), base_date)
                for k in HIST_FEATURES:
                    hv[k][r, c] = hb[k]
            feat.update(hv)
            prob = np.full((h, w), np.nan, np.float32)
            job["stage"] = f"Прогноз: {name}"
            write_job(jid, job)
            for s in range(0, len(rows), 50_000):
                rc = rows[s:s + 50_000]
                r, c = rc[:, 0], rc[:, 1]
                X = np.column_stack([np.full(len(rc), end_date.month, np.float32)] +
                                    [feat[k][r, c] for k in FEATURES[1:]])
                prob[r, c] = predict(horizon, kind, X)
                job["progress"] = int(50 + 50 * (n + (s + len(rc)) / max(1, len(rows))) / len(district_ids))
                write_job(jid, job)
            grid.write_tif(outdir / f"{did}.tif", np.nan_to_num(prob, nan=grid.NODATA), tr)
            legend = grid.save_png(prob, "risk", outdir / f"{did}.png")
            result.append({"id": did, "bounds": list(b), "png": f"{did}.png", "tif": f"{did}.tif"})
        job.update(status="done", progress=100, stage="Готово",
                   finished=dt.datetime.now().isoformat(),
                   result={"districts": result, "legend": legend,
                           "target_date": str(end_date), "horizon": horizon, "model": kind})
    except Exception as e:
        job.update(status="error", error=f"Ошибка расчёта рисков: {e}")
    write_job(jid, job)
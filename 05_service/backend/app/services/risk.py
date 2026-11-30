import datetime as dt
import json
import numpy as np
import requests
from shapely.geometry import shape, Point
from core.config import (RISK, WEATHER, ARTIFACTS, FORECAST_URLS, FEATURES, AGG_KEYS, RASTERS)
from core import geo, grid, climate

_LOCAL = {}

def write_job(jid, obj):
    p = RISK / "jobs" / f"{jid}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False))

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

def build_static(f, tr, shape_hw, res):
    did = f["properties"]["id"]
    cache = RISK / "static" / f"{did}_{res}.npz"
    if cache.exists():
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    g = shape(f["geometry"])
    h, w = shape_hw
    out = {}
    sf = geo.load_layer("settlements", [did])["features"] or geo.load_layer("settlements")["features"]
    pts = [Point(*ft["geometry"]["coordinates"]) for ft in sf if ft["geometry"]["type"] == "Point"]
    pops = [ft["properties"].get("population", 100) for ft in sf if ft["geometry"]["type"] == "Point"]
    radii = [ft["properties"].get("radius_km", 0.3) * 1000 for ft in sf if ft["geometry"]["type"] == "Point"]
    smask = grid.rasterize_geoms(pts, tr, shape_hw)
    pop_grid = grid.rasterize_geoms(pts, tr, shape_hw, values=pops)
    rad_grid = grid.rasterize_geoms(pts, tr, shape_hw, values=radii)
    out["dist_settl"] = np.clip(grid.edt_meters(smask, tr) - grid.nearest_values(smask, rad_grid), 0, None) / 1000
    out["pop_near"] = grid.nearest_values(smask, pop_grid)
    for key, name in [("dist_road", "roads"), ("dist_water", "water"), ("dist_power", "power"),
                      ("dist_rail", "rail"), ("dist_forest", "forest")]:
        feats = geo.load_layer(name, [did])["features"]
        if not feats:
            out[key] = np.full(shape_hw, np.nan, np.float32)
            continue
        geoms = [shape(ft["geometry"]) for ft in feats if ft.get("geometry")]
        out[key] = grid.edt_meters(grid.rasterize_geoms(geoms, tr, shape_hw), tr)
    for key, var in [("elev", "elev"), ("slope", "slope"), ("aspect", "aspect")]:
        src, str_ = grid.read_tif(RASTERS / "relief" / var / "region.tif")
        out[key] = grid.resample(src, str_, tr, shape_hw)
    lat = tr.f + (np.arange(h) + 0.5) * tr.e
    latg = np.repeat(lat[:, None], w, axis=1)
    out["zone"] = np.where(latg > 60, 3, np.where(out["elev"] > 1200, 4,
                           np.where(latg < 54.5, 1, 2))).astype(np.float32)
    for k in out:
        out[k] = grid.mask_by_geom(out[k], tr, g)
        out[k][out[k] == grid.NODATA] = np.nan
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out

def run_risk(jid, horizon, kind, district_ids, res):
    job = {"id": jid, "status": "running", "progress": 0, "horizon": horizon, "model": kind,
           "res": res, "districts": district_ids, "created": dt.datetime.now().isoformat()}
    write_job(jid, job)
    try:
        if not (ARTIFACTS / f"model_{horizon}_{kind}.joblib").exists():
            raise RuntimeError("Модель не обучена: запустите python -m ml.s07_train")
        cube = climate.load_cube()
        end_date = dt.date.today() + dt.timedelta(days=horizon // 24)
        fc = climate.forecast_daily_from_weather(cube, district_ids)
        agg_pts = climate.aggregates(cube, end_date, forecast=fc)
        xy = climate.cube_xy(cube)
        districts = {f["properties"]["id"]: f for f in geo.load_districts()}
        outdir = RISK / "jobs" / jid
        outdir.mkdir(parents=True, exist_ok=True)
        result, legend = [], None
        for n, did in enumerate(district_ids):
            f = districts[did]
            tr, w, h, b = grid.grid_for(shape(f["geometry"]).bounds, res)
            static = build_static(f, tr, (h, w), res)
            agg = {k: grid.idw(xy, agg_pts[k], tr, (h, w)) for k in AGG_KEYS}
            valid = np.isfinite(static["elev"])
            rows = np.argwhere(valid)
            prob = np.full((h, w), np.nan, np.float32)
            for s in range(0, len(rows), 50_000):
                rc = rows[s:s + 50_000]
                r, c = rc[:, 0], rc[:, 1]
                X = np.column_stack(
                    [np.full(len(rc), end_date.month, np.float32)] +
                    [static[k][r, c] for k in FEATURES[1:12]] +
                    [agg[k][r, c] for k in AGG_KEYS])
                prob[r, c] = predict(horizon, kind, X)
                job["progress"] = int(100 * (n + (s + len(rc)) / max(1, len(rows))) / len(district_ids))
                write_job(jid, job)
            grid.write_tif(outdir / f"{did}.tif", np.nan_to_num(prob, nan=grid.NODATA), tr)
            legend = grid.save_png(prob, "risk", outdir / f"{did}.png")
            result.append({"id": did, "bounds": list(b), "png": f"{did}.png", "tif": f"{did}.tif"})
        job.update(status="done", progress=100, finished=dt.datetime.now().isoformat(),
                   result={"districts": result, "legend": legend,
                           "target_date": str(end_date), "horizon": horizon, "model": kind})
    except Exception as e:
        job.update(status="error", error=f"Ошибка расчёта рисков: {e}")
    write_job(jid, job)
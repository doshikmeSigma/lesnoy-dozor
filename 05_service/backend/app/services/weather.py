import datetime as dt
import json
import time
import numpy as np
import requests
from shapely.geometry import shape
from core.config import WEATHER, RES_RISK, YANDEX_KEY, GISMETEO_KEY, CUBE_VARS
from core import geo, grid

class SourceUnavailable(Exception):
    pass

def _write_status(jid, obj):
    p = WEATHER / "jobs"; p.mkdir(parents=True, exist_ok=True)
    (p / f"{jid}.json").write_text(json.dumps(obj, ensure_ascii=False))

def _grid_points(sel):
    step = 0.25 if len(sel) <= 3 else 0.5
    b = [min(shape(f["geometry"]).bounds[0] for f in sel), min(shape(f["geometry"]).bounds[1] for f in sel),
         max(shape(f["geometry"]).bounds[2] for f in sel), max(shape(f["geometry"]).bounds[3] for f in sel)]
    lats = np.arange(b[1], b[3] + step, step)
    lons = np.arange(b[0], b[2] + step, step)
    lo, la = np.meshgrid(lons, lats)
    return np.column_stack([lo.ravel(), la.ravel()])

def _daily_from_hourly(times, t, p, w):
    days = {}
    for ts, ti, pi, wi in zip(times, t, p, w):
        days.setdefault(ts[:10], []).append((ti or 0.0, pi or 0.0, wi or 0.0))
    out = {}
    for d, rows in sorted(days.items()):
        a = np.array(rows, float)
        out[d] = {"tmean": a[:, 0].mean(), "tmax": a[:, 0].max(), "precip": a[:, 1].sum(),
                  "wind_max": a[:, 2].max(), "wind_mean": a[:, 2].mean()}
    return out

def _open_meteo(sel):
    xy = _grid_points(sel)
    per_point = []
    for i in range(0, len(xy), 20):
        batch = xy[i:i + 20]
        params = {"latitude": ",".join(f"{v:.4f}" for v in batch[:, 1]),
                  "longitude": ",".join(f"{v:.4f}" for v in batch[:, 0]),
                  "hourly": "temperature_2m,precipitation,wind_speed_10m",
                  "forecast_days": 4, "timezone": "UTC"}
        for attempt in range(3):
            try:
                r = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=120)
                r.raise_for_status()
                data = r.json()
                break
            except Exception:
                if attempt == 2:
                    raise SourceUnavailable()
                time.sleep(3)
        if isinstance(data, dict):
            data = [data]
        for d in data:
            h = d["hourly"]
            per_point.append(_daily_from_hourly(h["time"], h["temperature_2m"],
                                               h["precipitation"], h["wind_speed_10m"]))
        time.sleep(0.5)
    dates = sorted(per_point[0].keys())[1:4]
    vals = {v: np.array([[pp[d][v] for pp in per_point] for d in dates], np.float32) for v in CUBE_VARS}
    return {"xy": xy, "dates": dates, "vals": vals}

def _yandex(sel):
    if not YANDEX_KEY:
        raise SourceUnavailable()
    xy, per_point = [], []
    for f in sel:
        c = shape(f["geometry"]).centroid
        xy.append([c.x, c.y])
        try:
            r = requests.get("https://api.weather.yandex.ru/v2/forecast",
                             params={"lat": c.y, "lon": c.x, "hours": "true", "lang": "ru_RU"},
                             headers={"X-Yandex-API-Key": YANDEX_KEY}, timeout=60)
            r.raise_for_status()
            data = r.json()
        except Exception:
            raise SourceUnavailable()
        days = {}
        for fc in data.get("forecasts", [])[1:4]:
            hours = fc.get("hours", [])
            if hours:
                t = [h.get("temp", 0) for h in hours]
                p = [h.get("prec_mm", 0) for h in hours]
                w = [h.get("wind_speed", 0) for h in hours]
                days[fc["date"]] = {"tmean": float(np.mean(t)), "tmax": float(np.max(t)),
                                    "precip": float(np.sum(p)), "wind_max": float(np.max(w)),
                                    "wind_mean": float(np.mean(w))}
        per_point.append(days)
    dates = sorted(per_point[0].keys())[:3]
    vals = {v: np.array([[pp[d][v] for pp in per_point] for d in dates], np.float32) for v in CUBE_VARS}
    return {"xy": np.array(xy), "dates": dates, "vals": vals}

def _gismeteo(sel):
    if not GISMETEO_KEY:
        raise SourceUnavailable()
    raise SourceUnavailable()

def run_load(jid, source, district_ids):
    st = {"id": jid, "source": source, "status": "running", "started": dt.datetime.now().isoformat()}
    _write_status(jid, st)
    try:
        districts = geo.load_districts()
        sel = [f for f in districts if not district_ids or f["properties"]["id"] in set(district_ids)]
        if not sel:
            raise SourceUnavailable()
        data = {"open-meteo": _open_meteo, "yandex": _yandex, "gismeteo": _gismeteo}[source](sel)
        meta = {"source": source, "loaded_at": dt.datetime.now().isoformat(),
                "dates": data["dates"], "districts": {}}
        for f in sel:
            i = f["properties"]["id"]
            tr, w, h, b = grid.grid_for(shape(f["geometry"]).bounds, RES_RISK)
            bands = []
            for k in range(len(data["dates"])):
                for v in CUBE_VARS:
                    bands.append(grid.idw(data["xy"], data["vals"][v][k], tr, (h, w)))
            name = f"{i}.tif"
            grid.write_tif(WEATHER / name, np.stack(bands), tr)
            meta["districts"][str(i)] = {"bounds": list(b), "tif": name}
        (WEATHER / "latest.json").write_text(json.dumps(meta, ensure_ascii=False))
        st.update(status="done", message="Данные сформированы", meta=meta)
    except SourceUnavailable:
        st.update(status="error",
                  message="Ошибка загрузки данных. Источник не доступен. Попробуйте использовать другой источник.")
    except Exception as e:
        st.update(status="error", message=f"Ошибка загрузки данных: {e}")
    _write_status(jid, st)
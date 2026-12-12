import datetime as dt
import json
import os
import time
import numpy as np
import requests
from shapely.geometry import shape
from core.config import WEATHER, YANDEX_KEY, GISMETEO_KEY, CUBE_VARS
from core import geo, grid

RES_WX = float(os.getenv("LD_RES_WEATHER", "0.01"))
UA = {"User-Agent": "LesnoyDozor/1.1 (wildfire risk web service; contact: lesnoy-dozor@asu.ru)"}
_PROXY = os.getenv("LD_HTTP_PROXY", "")
PROXIES = {"http": _PROXY, "https": _PROXY} if _PROXY else None
OM_URL = "https://api.open-meteo.com/v1/forecast"
OM_DAILY = ("temperature_2m_mean,temperature_2m_max,precipitation_sum,"
            "wind_speed_10m_max,wind_speed_10m_mean")
MET_URL = "https://api.met.no/weatherapi/locationforecast/2.0/compact"


class SourceUnavailable(Exception):
    pass


def _write_status(jid, obj):
    p = WEATHER / "jobs"
    p.mkdir(parents=True, exist_ok=True)
    (p / f"{jid}.json").write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def _set(jid, st, **kw):
    st.update(kw)
    _write_status(jid, st)


def _bounds(sel):
    bs = [shape(f["geometry"]).bounds for f in sel]
    return (min(b[0] for b in bs), min(b[1] for b in bs),
            max(b[2] for b in bs), max(b[3] for b in bs))


def _grid_points(sel, step):
    w, s, e, n = _bounds(sel)
    lats = np.arange(s, n + step, step)
    lons = np.arange(w, e + step, step)
    lo, la = np.meshgrid(lons, lats)
    return np.column_stack([lo.ravel(), la.ravel()])


def _num(x, default=0.0):
    return default if x is None else float(x)


def _retry_wait(r, default):
    try:
        return max(default, int(float(r.headers.get("Retry-After", "0"))))
    except (TypeError, ValueError):
        return default


def _cache_path(tag, sel, step):
    w, s, e, n = _bounds(sel)
    key = f"{tag}_{step}_{w:.2f}_{s:.2f}_{e:.2f}_{n:.2f}_{dt.date.today()}.npz"
    return WEATHER / "cache" / key


def _cache_load(p):
    if p.exists() and time.time() - p.stat().st_mtime < 3 * 3600:
        with np.load(p, allow_pickle=False) as z:
            return {"xy": z["xy"], "dates": [str(d) for d in z["dates"]],
                    "vals": {v: z[v] for v in CUBE_VARS}}
    return None


def _cache_save(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, xy=data["xy"], dates=np.array(data["dates"], dtype="U10"),
                        **{v: data["vals"][v] for v in CUBE_VARS})


def _pack(per_point, xy):
    dates = sorted(per_point[0].keys())[1:4]
    vals = {v: np.array([[pp[d][v] for pp in per_point] for d in dates], np.float32)
            for v in CUBE_VARS}
    return {"xy": xy, "dates": dates, "vals": vals}


def _om_daily(d):
    n = len(d["time"])
    wmean = d.get("wind_speed_10m_mean") or [None] * n
    out = {}
    for i, day in enumerate(d["time"]):
        wmax = _num(d["wind_speed_10m_max"][i])
        out[day] = {"tmean": _num(d["temperature_2m_mean"][i]),
                    "tmax": _num(d["temperature_2m_max"][i]),
                    "precip": _num(d["precipitation_sum"][i]),
                    "wind_max": wmax,
                    "wind_mean": _num(wmean[i], 0.6 * wmax)}
    return out


def _open_meteo(sel, jid, st):
    step = 0.25 if len(sel) <= 3 else 0.5
    xy = _grid_points(sel, step)
    cp = _cache_path("om", sel, step)
    cached = _cache_load(cp)
    if cached:
        return cached
    per_point, last = [], "нет ответа"
    total = (len(xy) + 19) // 20
    for bi, i in enumerate(range(0, len(xy), 20)):
        batch = xy[i:i + 20]
        params = {"latitude": ",".join(f"{v:.4f}" for v in batch[:, 1]),
                  "longitude": ",".join(f"{v:.4f}" for v in batch[:, 0]),
                  "daily": OM_DAILY, "forecast_days": 4, "timezone": "UTC",
                  "wind_speed_unit": "ms"}
        data = None
        for attempt in range(6):
            try:
                r = requests.get(OM_URL, params=params, timeout=90, headers=UA, proxies=PROXIES)
            except requests.RequestException as e:
                last = f"сеть: {e}"
                time.sleep(4 * (attempt + 1))
                continue
            if r.status_code == 429:
                wait = _retry_wait(r, 60)
                last = "429: минутный лимит Open-Meteo"
                _set(jid, st, message=f"Лимит источника, пауза {wait} с…")
                time.sleep(wait)
                continue
            if r.status_code != 200:
                last = f"HTTP {r.status_code}: {r.text[:160]}"
                time.sleep(4 * (attempt + 1))
                continue
            try:
                data = r.json()
            except ValueError:
                last = "ответ не JSON"
                time.sleep(4)
                continue
            break
        if data is None:
            raise SourceUnavailable(f"Open-Meteo: {last}")
        if isinstance(data, dict):
            data = [data]
        for d in data:
            per_point.append(_om_daily(d["daily"]))
        _set(jid, st, progress=int(90 * (bi + 1) / total),
             message=f"Open-Meteo: пакет {bi + 1}/{total}")
        time.sleep(2.2)
    out = _pack(per_point, xy)
    _cache_save(cp, out)
    return out


def _metno_daily(js):
    days = {}
    for ts in js["properties"]["timeseries"]:
        day = ts["time"][:10]
        det = ts["data"]["instant"]["details"]
        row = days.setdefault(day, {"t": [], "w": [], "p": 0.0})
        if det.get("air_temperature") is not None:
            row["t"].append(det["air_temperature"])
        if det.get("wind_speed") is not None:
            row["w"].append(det["wind_speed"])
        for k, div in (("next_1_hours", 1.0), ("next_6_hours", 6.0)):
            if k in ts["data"]:
                p = ts["data"][k]["details"].get("precipitation_amount")
                if p is not None:
                    row["p"] += p / div
                break
    out = {}
    for day, row in sorted(days.items()):
        if not row["t"]:
            continue
        out[day] = {"tmean": float(np.mean(row["t"])), "tmax": float(np.max(row["t"])),
                    "precip": float(row["p"]),
                    "wind_max": float(np.max(row["w"])) if row["w"] else 0.0,
                    "wind_mean": float(np.mean(row["w"])) if row["w"] else 0.0}
    return out


def _metno(sel, jid, st):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    step = 0.5 if len(sel) <= 3 else 1.0
    xy = _grid_points(sel, step)
    cp = _cache_path("met", sel, step)
    cached = _cache_load(cp)
    if cached:
        return cached

    def fetch(pt):
        lon, lat = float(pt[0]), float(pt[1])
        last = "нет ответа"
        for attempt in range(4):
            try:
                r = requests.get(MET_URL, params={"lat": round(lat, 4), "lon": round(lon, 4)},
                                 headers=UA, timeout=60, proxies=PROXIES)
            except requests.RequestException as e:
                last = f"сеть: {e}"
                time.sleep(3 * (attempt + 1))
                continue
            if r.status_code == 200:
                return _metno_daily(r.json())
            last = f"HTTP {r.status_code}"
            if r.status_code == 403:
                raise SourceUnavailable("MET Norway 403: заблокирован User-Agent")
            time.sleep(15 if r.status_code == 429 else 3 * (attempt + 1))
        raise SourceUnavailable(f"MET Norway: {last}")

    per_point = [None] * len(xy)
    done = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        fm = {ex.submit(fetch, xy[i]): i for i in range(len(xy))}
        for f in as_completed(fm):
            per_point[fm[f]] = f.result()
            done += 1
            if done % 20 == 0 or done == len(xy):
                _set(jid, st, progress=int(90 * done / len(xy)),
                     message=f"MET Norway: {done}/{len(xy)}")
    out = _pack(per_point, xy)
    _cache_save(cp, out)
    return out


def _yandex(sel, jid, st):
    if not YANDEX_KEY:
        raise SourceUnavailable("Яндекс Погода: не задан YANDEX_WEATHER_KEY")
    xy, per_point = [], []
    for n, f in enumerate(sel):
        c = shape(f["geometry"]).centroid
        xy.append([c.x, c.y])
        try:
            r = requests.get("https://api.weather.yandex.ru/v2/forecast",
                             params={"lat": c.y, "lon": c.x, "hours": "true", "lang": "ru_RU"},
                             headers={"X-Yandex-API-Key": YANDEX_KEY, **UA},
                             timeout=60, proxies=PROXIES)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            raise SourceUnavailable(f"Яндекс Погода: {e}")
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
        _set(jid, st, progress=int(90 * (n + 1) / len(sel)))
    return _pack(per_point, np.array(xy))


def _gismeteo(sel, jid, st):
    if not GISMETEO_KEY:
        raise SourceUnavailable("GIS Метео: не задан GISMETEO_KEY")
    raise SourceUnavailable("GIS Метео: интеграция по ключу не реализована")


SOURCES = {"open-meteo": _open_meteo, "met-no": _metno, "yandex": _yandex, "gismeteo": _gismeteo}


def run_load(jid, source, district_ids):
    st = {"id": jid, "source": source, "status": "running", "progress": 0,
          "started": dt.datetime.now().isoformat()}
    _write_status(jid, st)
    try:
        districts = geo.load_districts()
        sel = [f for f in districts if not district_ids or f["properties"]["id"] in set(district_ids)]
        if not sel:
            raise SourceUnavailable("Нет выбранных районов")
        chain = ["open-meteo", "met-no"] if source == "auto" else [source]
        data, used, last = None, None, None
        for s in chain:
            fn = SOURCES.get(s)
            if fn is None:
                last = f"неизвестный источник {s}"
                continue
            try:
                data, used = fn(sel, jid, st), s
                break
            except SourceUnavailable as e:
                last = str(e)
                _set(jid, st, message=f"{s} недоступен, пробую следующий…")
        if data is None:
            raise SourceUnavailable(last or "источник недоступен")
        meta = {"source": used, "loaded_at": dt.datetime.now().isoformat(),
                "dates": data["dates"], "districts": {}}
        for n, f in enumerate(sel):
            i = f["properties"]["id"]
            tr, w, h, b = grid.grid_for(shape(f["geometry"]).bounds, RES_WX)
            bands = []
            for k in range(len(data["dates"])):
                for v in CUBE_VARS:
                    bands.append(grid.idw(data["xy"], data["vals"][v][k], tr, (h, w)))
            name = f"{i}.tif"
            grid.write_tif(WEATHER / name, np.stack(bands), tr)
            meta["districts"][str(i)] = {"bounds": list(b), "tif": name}
            _set(jid, st, progress=90 + int(10 * (n + 1) / len(sel)))
        (WEATHER / "latest.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        st.update(status="done", progress=100, message="Данные сформированы", meta=meta)
    except SourceUnavailable as e:
        st.update(status="error", detail=str(e),
                  message="Ошибка загрузки данных. Источник не доступен. Попробуйте использовать другой источник.")
    except Exception as e:
        st.update(status="error", detail=str(e), message=f"Ошибка загрузки данных: {e}")
    _write_status(jid, st)
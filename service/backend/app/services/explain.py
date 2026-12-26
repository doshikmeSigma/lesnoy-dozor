"""Почему модель видит риск в точке: вклад признаков (SHAP) по группам."""
import json
from functools import lru_cache
import numpy as np
import rasterio
from catboost import Pool
from core.config import RISK, FEATURES, RISK_LOW
from core import grid
from backend.app.services import risk

# название, вероятная причина, признаки, (признак, подпись, формат)
GROUPS = [
    ("Сухая погода", "высыхание горючих материалов", ("dry_days", "p7", "p14", "p21", "p28"),
     [("dry_days", "сухих дней", "{:.0f}"), ("p14", "осадки за 14 дней, мм", "{:.1f}")]),
    ("Температура", "жаркая погода", ("t7", "t14", "t30", "hot_days"), [("hot_days", "жарких дней", "{:.0f}")]),
    ("Ветер", "ветер, раздувающий огонь", ("wind",), [("wind_max", "максимум, м/с", "{:.1f}")]),
    ("Близость людей", "человеческий фактор", ("dist_settl", "pop_near", "dist_road", "dist_rail", "is_"),
     [("dist_settl", "до населённого пункта, км", "{:.1f}"), ("dist_road", "до дороги, м", "{:.0f}")]),
    ("Линии электропередачи", "возможное влияние ЛЭП", ("dist_power",), [("dist_power", "до ЛЭП, м", "{:.0f}")]),
    ("История пожаров", "повторные возгорания в этом месте", ("fire", "isdm"),
     [("prev_fire_dist_km", "до прошлого пожара, км", "{:.1f}"), ("fire_n10km_365d", "пожаров за год в 10 км", "{:.0f}")]),
    ("Растительность", "горючая растительность", ("lc_", "dist_forest"),
     [("lc_forest_frac_1km", "доля леса в 1 км", "{:.0%}"), ("lc_grass_frac_1km", "доля травы в 1 км", "{:.0%}")]),
    ("Рельеф и местность", "особенности местности", ("elev", "slope", "aspect", "zone", "dist_water"),
     [("slope", "уклон, °", "{:.0f}"), ("dist_water", "до воды, м", "{:.0f}")]),
    ("Сезон", "пожароопасный сезон", ("month", "doy"), [("month", "месяц", "{:.0f}")]),
]


def group_of(name):
    # порядок важен: dist_forest и prev_fire не должны попадать в чужие группы
    for i, (_, _, keys, _) in enumerate(GROUPS):
        if any(name == k or name.startswith(k) for k in keys):
            return i
    for i, (_, _, keys, _) in enumerate(GROUPS):
        if any(k in name for k in keys):
            return i
    return None


def boosters(m):
    if hasattr(m, "get_feature_importance"):
        yield m
    elif hasattr(m, "models"):
        for x in m.models:
            yield from boosters(x)
    elif hasattr(m, "calibrated_classifiers_"):
        for c in m.calibrated_classifiers_:
            yield from boosters(c.estimator)
    elif hasattr(m, "estimator"):
        yield from boosters(m.estimator)


@lru_cache(maxsize=4)
def _features(path):
    with np.load(path) as z:
        return z["X"], z["rc"]


def factors(model, x):
    pool = Pool(x.reshape(1, -1))
    shap = np.mean([b.get_feature_importance(pool, type="ShapValues")[0][:-1] for b in boosters(model)], axis=0)
    score = np.zeros(len(GROUPS))
    for name, v in zip(FEATURES, shap):
        g = group_of(name)
        if g is not None:
            score[g] += v
    total = score[score > 0].sum()
    out = []
    for i in np.argsort(-score):
        if score[i] <= 0:
            break
        title, cause, _, show = GROUPS[i]
        vals = [f"{label}: {fmt.format(x[FEATURES.index(k)])}" for k, label, fmt in show
                if np.isfinite(x[FEATURES.index(k)]) and x[FEATURES.index(k)] < 1e6]
        out.append({"title": title, "cause": cause, "share": int(round(100 * score[i] / total)), "details": vals})
    return out


def explain(jid, lon, lat):
    p = RISK / "jobs" / f"{jid}.json"
    if not p.exists():
        return None
    job = json.loads(p.read_text(encoding="utf-8"))
    for d in (job.get("result") or {}).get("districts", []):
        w, s, e, n = d["bounds"]
        feat = RISK / "jobs" / jid / f"{d['id']}_feat.npz"
        if not (w <= lon < e and s < lat <= n and feat.exists()):
            continue
        tif = RISK / "jobs" / jid / f"{d['id']}.tif"
        prob = float(grid.sample_tif(tif, [lon], [lat])[0])
        if not np.isfinite(prob) or prob < 0:
            continue
        out = {"prob": round(prob, 3), "factors": []}
        if prob >= RISK_LOW:
            with rasterio.open(str(tif)) as ds:
                rc = ds.index(lon, lat)
            X, cells = _features(str(feat))
            i = int(np.argmin(((cells - np.array(rc)) ** 2).sum(1)))
            out["factors"] = factors(risk._local_model(job["horizon"], "cat"), X[i])
        return out
    return None

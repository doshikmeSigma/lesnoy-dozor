import json
import os
import time
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape, Point
from shapely import STRtree
from shapely.prepared import prep
from scipy.spatial import cKDTree
from core.config import FIRES, ARTIFACTS, FEATURES, AGG_KEYS, RASTERS, CAL_FEATURES
from core import geo, climate, grid
from core.calendar import cal_features
from ml.s03_relief import sample_relief
from ml.features_hist import HistIndex, HIST_FEATURES

RNG = np.random.default_rng(42)
NEG_BUFFER = 500.0
NEG_SPACING = 1000.0
WINTER_FRAC = float(os.getenv("LD_WINTER_FRAC", "0.5"))
_BAD_TILES = set()

def sample_relief_safe(lon, lat):
    lon = np.asarray(lon, float); lat = np.asarray(lat, float)
    out = np.full((len(lon), 3), np.nan)
    keys = np.floor(lat).astype(int) * 1000 + np.floor(lon).astype(int)
    uniq = np.unique(keys)
    for n, k in enumerate(uniq):
        m = keys == k
        if k in _BAD_TILES:
            continue
        ok = False
        for attempt in range(3):
            try:
                out[m] = sample_relief(lon[m], lat[m])
                ok = True
                break
            except KeyboardInterrupt:
                raise
            except Exception as e:
                if attempt < 2:
                    time.sleep(5 * (attempt + 1))
                else:
                    print(f"[s06] тайл N{k//1000} E{k%1000}: {type(e).__name__} — NaN для {int(m.sum())} точек")
        if not ok:
            _BAD_TILES.add(k)
        if (n + 1) % 10 == 0 or n + 1 == len(uniq):
            print(f"[s06] рельеф: тайлов {n+1}/{len(uniq)}, недоступно {len(_BAD_TILES)}")
    bad = int(np.isnan(out[:, 0]).sum())
    if bad:
        print(f"[s06] ВНИМАНИЕ: рельеф NaN у {bad}/{len(lon)} точек. "
              f"Повтори запуск позже (или через прокси) — докачаются только недостающие тайлы.")
    return out

def to_local_many(geoms):
    def f(coords):
        x, y = geo.TO_LOCAL.transform(coords[:, 0], coords[:, 1])
        return np.column_stack([x, y])
    return shapely.transform(np.asarray(geoms, dtype=object), f)

def layer_local(name):
    fc = geo.load_layer(name)
    raw = [shape(f["geometry"]) for f in fc["features"] if f.get("geometry")]
    geoms = list(to_local_many(raw)) if raw else []
    return geoms, (STRtree(geoms) if geoms else None), fc["features"]

def nearest(tree, geoms, pts):
    if tree is None:
        return np.full(len(pts), np.nan), np.zeros(len(pts), int)
    idx = tree.nearest(pts)
    d = shapely.distance(pts, np.asarray(geoms, dtype=object)[idx])
    return d, idx

def main():
    t0 = time.time()
    fires = geo.load_json(FIRES / "points.geojson")["features"]
    region_local = to_local_many([shape(geo.load_region()["geometry"])])[0]
    region_prep = prep(region_local)
    fx = np.array([f["geometry"]["coordinates"][0] for f in fires])
    fy = np.array([f["geometry"]["coordinates"][1] for f in fires])
    fdates = np.array([f["properties"]["date"] for f in fires], dtype="U10")
    fdates_d = fdates.astype("datetime64[D]")
    fxy = np.column_stack(geo.TO_LOCAL.transform(fx, fy))
    flon, flat = fx, fy
    ftree = cKDTree(fxy)
    fyears_arr = fdates_d.astype("datetime64[Y]").astype(int) + 1970
    year_data = {}
    for yy in np.unique(fyears_arr):
        m = fyears_arr == yy
        xy, dd = fxy[m], fdates_d[m]
        o = np.argsort(dd)
        year_data[int(yy)] = (cKDTree(xy) if len(xy) else None, dd[o], xy[o])
    order = np.argsort(fdates_d)
    sorted_dates = fdates_d[order]
    sorted_xy = fxy[order]

    def fire_in_window(cand, base, target, radius=1000):
        lo = np.searchsorted(sorted_dates, base, side="right")
        hi = np.searchsorted(sorted_dates, target, side="right")
        if hi <= lo:
            return False
        pts = sorted_xy[lo:hi]
        d2 = (pts[:, 0] - cand[0]) ** 2 + (pts[:, 1] - cand[1]) ** 2
        return bool((d2 < radius * radius).any())

    def burned_before(cand, target):
        Y = int(target.astype("datetime64[Y]").astype(int)) + 1970
        for yy in (Y - 1, Y):
            t = year_data.get(yy)
            if not t or t[0] is None:
                continue
            tree, dd, xy = t
            for j in tree.query_ball_point(cand, NEG_BUFFER):
                if yy == Y - 1 or dd[j] < target:
                    return True
        return False

    layers = {n: layer_local(n) for n in ["settlements", "roads", "water", "power", "rail", "forest"]}
    settl_geoms, settl_tree, settl_feats = layers["settlements"]
    pops = np.array([f["properties"].get("population", 100) for f in settl_feats], float)
    radii = np.array([f["properties"].get("radius_km", 0.3) * 1000 for f in settl_feats], float)
    print(f"Слои загружены за {time.time() - t0:.0f} с")
    b = region_local.bounds
    verts = []
    for n in ("roads", "water", "settlements"):
        for g in layers[n][0][:: max(1, len(layers[n][0]) // 3000)]:
            c = shapely.get_coordinates(g)
            verts.append(c[:: max(1, len(c) // 5)])
    verts = np.vstack(verts) if verts else np.empty((0, 2))

    def compute_static(xy_local, lon, lat):
        pts = shapely.points(xy_local[:, 0], xy_local[:, 1])
        d_settl, idx = nearest(settl_tree, settl_geoms, pts)
        rad = radii[idx] if len(radii) else np.zeros(len(pts))
        out = {"dist_settl": np.clip(d_settl - rad, 0, None) / 1000,
               "pop_near": pops[idx] if len(pops) else np.zeros(len(pts))}
        for key, name in [("dist_road", "roads"), ("dist_water", "water"),
                          ("dist_forest", "forest"), ("dist_power", "power"), ("dist_rail", "rail")]:
            out[key] = nearest(layers[name][1], layers[name][0], pts)[0]
        rel = sample_relief_safe(lon, lat)
        out["elev"], out["slope"], out["aspect"] = rel[:, 0], rel[:, 1], rel[:, 2]
        out["zone"] = np.where(lat > 60, 3, np.where(rel[:, 0] > 1200, 4,
                               np.where(lat < 54.5, 1, 2))).astype(float)
        for key, var in [("lc_forest_frac_1km", "forest"), ("lc_grass_frac_1km", "grass"),
                         ("lc_wetland_frac_1km", "wetland"),
                         ("lc_forest_frac_3km", "forest_3km"), ("lc_grass_frac_3km", "grass_3km"),
                         ("lc_wetland_frac_3km", "wetland_3km"),
                         ("lc_forest_frac_5km", "forest_5km"), ("lc_grass_frac_5km", "grass_5km"),
                         ("lc_wetland_frac_5km", "wetland_5km")]:
            out[key] = grid.sample_tif(RASTERS / "landcover" / f"{var}.tif", lon, lat)
        return out

    static_pos = compute_static(fxy, flon, flat)
    for i, f in enumerate(fires):
        for k, v in static_pos.items():
            f["properties"][k] = None if not np.isfinite(v[i]) else round(float(v[i]), 3)
    geo.save_json(FIRES / "points_enriched.geojson", {"type": "FeatureCollection", "features": fires})

    d0, d1 = fdates_d.min(), fdates_d.max()
    ndays = int((d1 - d0).astype(int)) + 1
    all_days = d0 + np.arange(ndays).astype("timedelta64[D]")
    mm = all_days.astype("datetime64[M]").astype(int) % 12 + 1
    winter_mask = np.isin(mm, [1, 2, 3, 11, 12])
    winter_days = all_days[winter_mask]
    nonwinter_days = all_days[~winter_mask]

    def sample_negatives(h, n_needed, idx=None, rng=None, mode="hard", wpool=None, nwpool=None):
        if idx is None:
            idx = np.arange(len(fires))
        if rng is None:
            rng = RNG
        if wpool is None:
            wpool = winter_days
        if nwpool is None:
            nwpool = nonwinter_days
        neg_xy, neg_dates, neg_types = [], [], []
        acc_tree = None
        base_d = fdates_d[idx] - np.timedelta64(h, "D")

        def accept(cand, target, typ):
            nonlocal acc_tree
            neg_xy.append(cand)
            neg_dates.append(str(target))
            neg_types.append(typ)
            if len(neg_xy) % 256 == 0:
                acc_tree = cKDTree(np.array(neg_xy))

        def ok(cand, base, target):
            if not region_prep.contains(Point(cand)):
                return False
            if burned_before(cand, target):
                return False
            if fire_in_window(cand, base, target, 1000):
                return False
            if ftree.query(cand)[0] < NEG_SPACING:
                return False
            if acc_tree is not None and acc_tree.query(cand)[0] < NEG_SPACING:
                return False
            return True

        if mode == "hard":
            for (x, y), d, base in zip(fxy[idx], fdates[idx], base_d):
                target = np.datetime64(d, "D")
                for _ in range(80):
                    ang = rng.uniform(0, 2 * np.pi)
                    rad = rng.uniform(1500, 15000)
                    cand = (x + rad * np.cos(ang), y + rad * np.sin(ang))
                    if ok(cand, base, target):
                        accept(cand, target, "hard")
                        break
        need = n_needed - len(neg_xy)
        tries = 0
        while need > 0 and tries < need * 120:
            tries += 1
            winter = len(wpool) and rng.random() < WINTER_FRAC
            if winter and len(verts):
                v = verts[rng.integers(len(verts))]
                cand = (v[0] + rng.normal(0, 8000), v[1] + rng.normal(0, 8000))
            elif len(verts) and rng.random() < 0.6:
                v = verts[rng.integers(len(verts))]
                cand = (v[0] + rng.normal(0, 8000), v[1] + rng.normal(0, 8000))
            else:
                cand = (rng.uniform(b[0], b[2]), rng.uniform(b[1], b[3]))
            if winter:
                target = wpool[int(rng.integers(len(wpool)))]
                typ = "winter"
            elif len(nwpool):
                target = nwpool[int(rng.integers(len(nwpool)))]
                typ = "rand"
            else:
                target = d0 + np.timedelta64(int(rng.integers(0, ndays)), "D")
                typ = "rand"
            base = target - np.timedelta64(h, "D")
            if ok(cand, base, target):
                accept(cand, target, typ)
                need -= 1
        return np.array(neg_xy), neg_dates, neg_types

    cube = climate.load_cube()
    dmin, dmax = str(min(fdates)), str(max(fdates))
    need_start = str(np.datetime64(dmin, "D") - np.timedelta64(33, "D"))
    if str(cube["dates"][0]) > need_start or str(cube["dates"][-1]) < dmax:
        raise RuntimeError(f"Куб не покрывает период: нужно {need_start}..{dmax}, "
                           f"есть {cube['dates'][0]}..{cube['dates'][-1]}")
    hist = HistIndex.load()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    fyears = np.array([int(d[:4]) for d in fdates])
    vy = int(fyears.max()) - 1
    tr_idx = np.where(fyears < vy)[0]
    n_extra = len(tr_idx)
    rng_extra = np.random.default_rng(123)
    yy_all = all_days.astype("datetime64[Y]").astype(int) + 1970
    train_day_mask = yy_all < vy
    train_winter = all_days[winter_mask & train_day_mask]
    train_nonwinter = all_days[~winter_mask & train_day_mask]
    neg_counts = {}
    for h, hours in [(1, 24), (2, 48), (3, 72)]:
        t3 = time.time()
        neg_xy, neg_dates, neg_types = sample_negatives(h, len(fires), mode="hard")
        ex_xy, ex_dates, ex_types = sample_negatives(h, n_extra, tr_idx, rng_extra,
                                                     mode="rand", wpool=train_winter, nwpool=train_nonwinter)
        if len(ex_dates):
            neg_xy = np.vstack([neg_xy, ex_xy])
            neg_dates = neg_dates + ex_dates
            neg_types = neg_types + ex_types
        print(f"  доп. train-негативов (rand/winter): {len(ex_dates)}; всего негативов {len(neg_xy)}")
        neg_lon, neg_lat = geo.TO_LL.transform(neg_xy[:, 0], neg_xy[:, 1])
        static_neg = compute_static(neg_xy, neg_lon, neg_lat)
        all_lon = np.concatenate([flon, neg_lon])
        all_lat = np.concatenate([flat, neg_lat])
        target_dates = np.concatenate([fdates, np.array(neg_dates, dtype="U10")])
        labels = np.concatenate([np.ones(len(fires)), np.zeros(len(neg_xy))]).astype(int)
        static_h = {k: np.concatenate([static_pos[k], static_neg[k]]) for k in static_pos}
        agg = climate.aggregates_at_points(cube, all_lon, all_lat, target_dates,
                                           horizon_days=h, noise=True)
        target_d = target_dates.astype("datetime64[D]")
        base_d = target_d - np.timedelta64(h, "D")
        all_xy = np.column_stack(geo.TO_LOCAL.transform(all_lon, all_lat))
        hp = hist.at_points(all_xy, base_d)
        month = np.array([int(d[5:7]) for d in target_dates], float)
        data = {"id": np.arange(len(labels)), "x": all_lon, "y": all_lat, "fire": labels,
                "date_base": base_d.astype("U10"), "date_target": target_dates,
                "year": [int(d[:4]) for d in target_dates], "month": month,
                "neg_type": ["pos"] * len(fires) + neg_types}
        for k, v in static_h.items():
            data[k] = v
        for k in AGG_KEYS:
            data[k] = agg[k]
        for k in HIST_FEATURES:
            data[k] = hp[k]
        cal = {k: np.empty(len(labels), np.float32) for k in CAL_FEATURES}
        for d in np.unique(target_dates):
            cf = cal_features(d)
            sel = target_dates == d
            for k in CAL_FEATURES:
                cal[k][sel] = cf[k]
        data.update(cal)
        df = pd.DataFrame(data)[["id", "x", "y", "fire", "date_base", "date_target",
                                 "year", "neg_type"] + FEATURES]
        df.to_parquet(ARTIFACTS / f"dataset_{h}d.parquet", index=False)
        neg_counts[str(hours)] = len(neg_xy)
        print(f"Датасет {hours} ч: {df.shape}, баланс {df.fire.mean():.2f}, "
              f"негативов {len(neg_xy)}, {time.time() - t3:.0f} с")
        print(df.neg_type.value_counts().to_string())
    (ARTIFACTS / "dataset_meta.json").write_text(json.dumps(
        {"n_pos": len(fires), "n_neg_per_horizon": neg_counts,
         "val_test_balance": "1:1 hard", "features": FEATURES,
         "history_features": HIST_FEATURES, "calendar_features": CAL_FEATURES,
         "history_cutoff": "strictly < date_base",
         "negative_sampling": "val/test: hard 1.5-15 km same-day for EVERY fire (1:1, honest); "
                              f"train: hard + extra random/winter (LD_WINTER_FRAC={WINTER_FRAC:g}, winter near roads/settlements, train years only); "
                              "never-burned check (this+prev year, 500 m buffer); no fire within 1 km in (base,target]; "
                              "negatives >=1 km from fires and from each other"},
        ensure_ascii=False), encoding="utf-8")
    print(f"Готово за {time.time() - t0:.0f} с")

if __name__ == "__main__":
    _t = time.time()
    main()
    print(f"Время: {time.time() - _t:.0f} с")
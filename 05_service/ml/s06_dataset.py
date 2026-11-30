import json
import time
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape, Point
from shapely import STRtree
from shapely.prepared import prep
from scipy.spatial import cKDTree
from core.config import FIRES, ARTIFACTS, FEATURES, AGG_KEYS
from core import geo, climate
from ml.s03_relief import sample_relief

RNG = np.random.default_rng(42)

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
    fxy = np.column_stack(geo.TO_LOCAL.transform(fx, fy))
    fire_tree = cKDTree(fxy)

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

    def accept(xy):
        if fire_tree.query(xy)[0] < 1000:
            return False
        return bool(region_prep.contains(Point(xy)))

    t1 = time.time()
    neg_xy, neg_dates = [], []
    for (x, y), d in zip(fxy, fdates):
        for _ in range(40):
            ang, rad = RNG.uniform(0, 2 * np.pi), RNG.uniform(2000, 25000)
            cand = (x + rad * np.cos(ang), y + rad * np.sin(ang))
            if accept(cand):
                neg_xy.append(cand)
                neg_dates.append(d)
                break
    years = sorted({int(d[:4]) for d in fdates})
    months = np.array([int(d[5:7]) for d in fdates])
    need = len(fires) - len(neg_xy)
    tries = 0
    while need > 0 and tries < need * 60:
        tries += 1
        if len(verts) and RNG.random() < 0.6:
            v = verts[RNG.integers(len(verts))]
            cand = (v[0] + RNG.normal(0, 8000), v[1] + RNG.normal(0, 8000))
        else:
            cand = (RNG.uniform(b[0], b[2]), RNG.uniform(b[1], b[3]))
        if not accept(cand):
            continue
        y = int(RNG.choice(years))
        m = int(RNG.choice(months))
        dd = int(RNG.integers(1, 28))
        neg_xy.append(cand)
        neg_dates.append(f"{y}-{m:02d}-{dd:02d}")
        need -= 1
    neg_xy = np.array(neg_xy)
    print(f"Позитивов: {len(fires)}, негативов: {len(neg_xy)} за {time.time() - t1:.0f} с")

    all_xy = np.vstack([fxy, neg_xy])
    all_lon, all_lat = geo.TO_LL.transform(all_xy[:, 0], all_xy[:, 1])
    target_dates = np.concatenate([fdates, np.array(neg_dates, dtype="U10")])
    labels = np.concatenate([np.ones(len(fires)), np.zeros(len(neg_xy))]).astype(int)
    pts = shapely.points(all_xy[:, 0], all_xy[:, 1])

    t2 = time.time()
    d_settl, idx = nearest(settl_tree, settl_geoms, pts)
    static = {"dist_settl": np.clip(d_settl - radii[idx], 0, None) / 1000,
              "pop_near": pops[idx] if len(pops) else np.zeros(len(pts))}
    for key, name in [("dist_road", "roads"), ("dist_water", "water"), ("dist_forest", "forest"),
                      ("dist_power", "power"), ("dist_rail", "rail")]:
        static[key] = nearest(layers[name][1], layers[name][0], pts)[0]
    rel = sample_relief(all_lon, all_lat)
    static["elev"], static["slope"], static["aspect"] = rel[:, 0], rel[:, 1], rel[:, 2]
    static["zone"] = np.where(all_lat > 60, 3, np.where(rel[:, 0] > 1200, 4,
                              np.where(all_lat < 54.5, 1, 2))).astype(float)
    month = np.array([int(d[5:7]) for d in target_dates], float)
    print(f"Статические предикторы за {time.time() - t2:.0f} с")

    for i, f in enumerate(fires):
        for k, v in static.items():
            f["properties"][k] = None if not np.isfinite(v[i]) else round(float(v[i]), 3)
    geo.save_json(FIRES / "points_enriched.geojson", {"type": "FeatureCollection", "features": fires})

    cube = climate.load_cube()
    dmin, dmax = str(min(target_dates)), str(max(target_dates))
    need_start = str(np.datetime64(dmin, "D") - np.timedelta64(30, "D"))
    if str(cube["dates"][0]) > need_start or str(cube["dates"][-1]) < dmax:
        raise RuntimeError(f"Куб не покрывает период: нужно {need_start}..{dmax}, "
                           f"есть {cube['dates'][0]}..{cube['dates'][-1]}")
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    for h, hours in [(1, 24), (2, 48), (3, 72)]:
        t3 = time.time()
        agg = climate.aggregates_at_points(cube, all_lon, all_lat, target_dates,
                                           horizon_days=h, noise=True)
        base = np.array([str(np.datetime64(d, "D") - np.timedelta64(h, "D")) for d in target_dates])
        df = pd.DataFrame({"id": np.arange(len(labels)), "x": all_lon, "y": all_lat,
                           "fire": labels, "date_base": base, "date_target": target_dates,
                           "year": [int(d[:4]) for d in target_dates], "month": month})
        for k, v in static.items():
            df[k] = v
        for k in AGG_KEYS:
            df[k] = agg[k]
        df = df[["id", "x", "y", "fire", "date_base", "date_target", "year"] + FEATURES]
        df.to_parquet(ARTIFACTS / f"dataset_{h}d.parquet", index=False)
        print(f"Датасет {hours} ч: {df.shape}, баланс {df.fire.mean():.2f}, {time.time() - t3:.0f} с")
    (ARTIFACTS / "dataset_meta.json").write_text(json.dumps(
        {"n_pos": len(fires), "n_neg": len(neg_xy), "features": FEATURES}, ensure_ascii=False))
    print(f"Готово за {time.time() - t0:.0f} с")

if __name__ == "__main__":
    import time
    _t = time.time()
    main()
    print(f"Время: {time.time() - _t:.0f} с")
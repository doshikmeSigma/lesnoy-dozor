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
    fdates_d = fdates.astype("datetime64[D]")
    fxy = np.column_stack(geo.TO_LOCAL.transform(fx, fy))
    flon, flat = fx, fy

    # spatial index + date-sorted index for horizon-aware temporal exclusion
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
        rel = sample_relief(lon, lat)
        out["elev"], out["slope"], out["aspect"] = rel[:, 0], rel[:, 1], rel[:, 2]
        out["zone"] = np.where(lat > 60, 3, np.where(rel[:, 0] > 1200, 4,
                               np.where(lat < 54.5, 1, 2))).astype(float)
        return out

    # positives enriched once (for the map attribute table)
    static_pos = compute_static(fxy, flon, flat)
    for i, f in enumerate(fires):
        for k, v in static_pos.items():
            f["properties"][k] = None if not np.isfinite(v[i]) else round(float(v[i]), 3)
    geo.save_json(FIRES / "points_enriched.geojson", {"type": "FeatureCollection", "features": fires})

    years_pool = sorted({int(d[:4]) for d in fdates})
    months_pool = np.array([int(d[5:7]) for d in fdates])

    def sample_negatives(h, n_needed):
        neg_xy, neg_dates = [], []
        base_d = fdates_d - np.timedelta64(h, "D")
        # hard negatives: near a fire (1.5-15 km), same target day, no ignition within 1 km in the window
        for (x, y), d, base in zip(fxy, fdates, base_d):
            for _ in range(60):
                ang = RNG.uniform(0, 2 * np.pi)
                rad = RNG.uniform(1500, 15000)
                cand = (x + rad * np.cos(ang), y + rad * np.sin(ang))
                if not region_prep.contains(Point(cand)):
                    continue
                if fire_in_window(cand, base, np.datetime64(d, "D"), 1000):
                    continue
                neg_xy.append(cand)
                neg_dates.append(d)
                break
        # random fill: near roads/water/settlements and uniform, horizon-aware exclusion
        need = n_needed - len(neg_xy)
        tries = 0
        while need > 0 and tries < need * 80:
            tries += 1
            if len(verts) and RNG.random() < 0.6:
                v = verts[RNG.integers(len(verts))]
                cand = (v[0] + RNG.normal(0, 8000), v[1] + RNG.normal(0, 8000))
            else:
                cand = (RNG.uniform(b[0], b[2]), RNG.uniform(b[1], b[3]))
            if not region_prep.contains(Point(cand)):
                continue
            y = int(RNG.choice(years_pool))
            m = int(RNG.choice(months_pool))
            dd = int(RNG.integers(1, 28))
            target = np.datetime64(f"{y}-{m:02d}-{dd:02d}", "D")
            base = target - np.timedelta64(h, "D")
            if fire_in_window(cand, base, target, 1000):
                continue
            neg_xy.append(cand)
            neg_dates.append(f"{y}-{m:02d}-{dd:02d}")
            need -= 1
        return np.array(neg_xy), neg_dates

    cube = climate.load_cube()
    dmin, dmax = str(min(fdates)), str(max(fdates))
    need_start = str(np.datetime64(dmin, "D") - np.timedelta64(33, "D"))
    if str(cube["dates"][0]) > need_start or str(cube["dates"][-1]) < dmax:
        raise RuntimeError(f"Куб не покрывает период: нужно {need_start}..{dmax}, "
                           f"есть {cube['dates'][0]}..{cube['dates'][-1]}")
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    for h, hours in [(1, 24), (2, 48), (3, 72)]:
        t3 = time.time()
        neg_xy, neg_dates = sample_negatives(h, len(fires))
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
        month = np.array([int(d[5:7]) for d in target_dates], float)
        data = {"id": np.arange(len(labels)), "x": all_lon, "y": all_lat, "fire": labels,
                "date_base": base_d.astype("U10"), "date_target": target_dates,
                "year": [int(d[:4]) for d in target_dates], "month": month}
        for k, v in static_h.items():
            data[k] = v
        for k in AGG_KEYS:
            data[k] = agg[k]
        df = pd.DataFrame(data)[["id", "x", "y", "fire", "date_base", "date_target", "year"] + FEATURES]
        df.to_parquet(ARTIFACTS / f"dataset_{h}d.parquet", index=False)
        print(f"Датасет {hours} ч: {df.shape}, баланс {df.fire.mean():.2f}, "
              f"негативов {len(neg_xy)}, {time.time() - t3:.0f} с")

    (ARTIFACTS / "dataset_meta.json").write_text(json.dumps(
        {"n_pos": len(fires), "n_neg_per_horizon": len(fires), "features": FEATURES,
         "negative_sampling": "per-horizon: hard negatives 1.5-15 km from fires + random fill; "
                              "no fire within 1 km inside the prediction window (base, target]"},
        ensure_ascii=False))
    print(f"Готово за {time.time() - t0:.0f} с")


if __name__ == "__main__":
    _t = time.time()
    main()
    print(f"Время: {time.time() - _t:.0f} с")
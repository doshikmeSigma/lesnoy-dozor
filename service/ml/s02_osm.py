import argparse
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from shapely.geometry import shape, mapping
from shapely import STRtree
from shapely.prepared import prep
from core.config import LAYERS, REGION_NAME
from core import geo

PREFIX = f'[out:json][timeout:900];area["name"="{REGION_NAME}"]["boundary"="administrative"]->.r;'
QUERIES = {
    "settlements": 'nwr"place"~"^(city|town|village|hamlet)$";out center tags;',
    "roads": 'way"highway"~"^(motorway|trunk|primary|secondary|tertiary|unclassified|track)$";out geom;',
    "rail": 'way"railway"="rail";out geom;',
    "power": 'way"power"="line";out geom;',
    "water": ('way"waterway"~"^(river|stream|canal)$";out geom;'
              'way"natural"="water";out geom;'
              'relation"natural"="water";out geom;'),
    "airports": 'nwr"aeroway"="aerodrome";out center tags;',
    "forest": ('way"landuse"="forest";out geom;'
               'way"natural"="wood";out geom;'
               'relation"landuse"="forest";out geom;'
               'relation"natural"="wood";out geom;'),
}
PLACE_POP = {"city": 50000, "town": 8000, "village": 500, "hamlet": 50}


def enrich(layer, f):
    p = f["properties"]
    if layer == "settlements":
        try:
            pop = int(str(p.get("population", "")).split()[0].replace(",", ""))
        except (ValueError, IndexError):
            pop = PLACE_POP.get(p.get("place"), 100)
        p["population"] = pop
        p["radius_km"] = round(min(5.0, 0.2 + 0.5 * math.sqrt(pop / 10000)), 3)
        p["name"] = p.get("name", "НП")
    return f


def fetch_layer(layer, q, dg, tree, preps, force):
    target = LAYERS / layer / "all.geojson"
    if target.exists() and not force:
        return f"{layer}: уже загружен, пропуск"
    t0 = time.time()
    els = geo.overpass(PREFIX + q)["elements"]
    feats = [enrich(layer, f) for f in geo.elements_to_features(els)]
    out = []
    for f in feats:
        g = shape(f["geometry"])
        if g.geom_type != "Point":
            g = g.simplify(0.0005)
            if g.is_empty:
                continue
            f["geometry"] = mapping(g)
        out.append(f)
    geo.save_json(target, {"type": "FeatureCollection", "features": out})
    per = {i: [] for i, _ in dg}
    for f in out:
        g = shape(f["geometry"])
        cand = sorted(tree.query(g, predicate="intersects"))
        if g.geom_type == "Point":
            for k in cand:
                if preps[k].contains(g):
                    per[dg[k][0]].append(f)
                    break
        else:
            for k in cand:
                part = g.intersection(dg[k][1])
                if not part.is_empty:
                    per[dg[k][0]].append({**f, "geometry": mapping(part)})
    for i, fs in per.items():
        geo.save_json(LAYERS / layer / f"{i}.geojson", {"type": "FeatureCollection", "features": fs})
    return f"{layer}: {len(out)} объектов, {time.time() - t0:.0f} с"


def main(forest=True, force=False, only=None, workers=3):
    districts = geo.load_districts()
    dg = [(f["properties"]["id"], shape(f["geometry"])) for f in districts]
    tree = STRtree([g for _, g in dg])
    preps = [prep(g) for _, g in dg]
    tasks = [(l, q) for l, q in QUERIES.items()
             if (not only or l in only) and (forest or l != "forest")]
    errors = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(fetch_layer, l, q, dg, tree, preps, force): l for l, q in tasks}
        for f in as_completed(futs):
            layer = futs[f]
            try:
                print(f.result(), flush=True)
            except Exception as e:
                errors.append(layer)
                print(f"{layer}: ОШИБКА {e}", flush=True)
    missing = [l for l, _ in tasks if not (LAYERS / l / "all.geojson").exists()]
    if errors or missing:
        raise RuntimeError(f"Не загружены слои: {sorted(set(errors + missing))}. "
                           f"Повтори запуск — готовые слои будут пропущены.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--forest", action="store_true")
    ap.add_argument("--no-forest", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    only = {s.strip() for s in a.only.split(",") if s.strip()} or None
    _t = time.time()
    main(not a.no_forest, a.force, only, a.workers)
    print(f"Время: {time.time() - _t:.0f} с")
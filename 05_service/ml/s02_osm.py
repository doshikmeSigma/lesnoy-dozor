import argparse
import math
import time
from shapely.geometry import shape, mapping
from shapely import STRtree
from core.config import LAYERS, REGION_NAME
from core import geo

PREFIX = f'[out:json][timeout:900];area["name"="{REGION_NAME}"]["boundary"="administrative"]->.r;'
QUERIES = {
    "settlements": 'nwr["place"~"^(city|town|village|hamlet)$"](area.r);out center tags;',
    "roads": 'way["highway"~"^(motorway|trunk|primary|secondary|tertiary|unclassified|track)$"](area.r);out geom;',
    "rail": 'way["railway"="rail"](area.r);out geom;',
    "power": 'way["power"="line"](area.r);out geom;',
    "water": ('way["waterway"~"^(river|stream|canal)$"](area.r);out geom;'
              'way["natural"="water"](area.r);out geom;'
              'relation["natural"="water"](area.r);out geom;'),
    "airports": 'nwr["aeroway"="aerodrome"](area.r);out center tags;',
    "forest": 'way["landuse"="forest"](area.r);out geom;way["natural"="wood"](area.r);out geom;',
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

def main(with_forest=False, force=False, only=None):
    districts = geo.load_districts()
    dg = [(f["properties"]["id"], shape(f["geometry"])) for f in districts]
    tree = STRtree([g for _, g in dg])
    for layer, q in QUERIES.items():
        if only and layer not in only:
            continue
        if layer == "forest" and not with_forest and not (only and "forest" in only):
            print("лес пропущен (включите --forest)")
            continue
        target = LAYERS / layer / "all.geojson"
        if target.exists() and not force:
            print(f"{layer}: уже загружен, пропуск")
            continue
        t0 = time.time()
        print("Загрузка слоя:", layer)
        feats = [enrich(layer, f) for f in geo.elements_to_features(geo.overpass(PREFIX + q)["elements"])]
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
                    if dg[k][1].contains(g):
                        per[dg[k][0]].append(f)
                        break
            else:
                for k in cand:
                    part = g.intersection(dg[k][1])
                    if not part.is_empty:
                        per[dg[k][0]].append({**f, "geometry": mapping(part)})
        for i, fs in per.items():
            geo.save_json(LAYERS / layer / f"{i}.geojson", {"type": "FeatureCollection", "features": fs})
        print(f"  {layer}: {len(out)} объектов, {time.time() - t0:.0f} с")
        time.sleep(3)

if __name__ == "__main__":
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("--forest", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    only = {s.strip() for s in args.only.split(",") if s.strip()} or None
    _t = time.time()
    main(args.forest, args.force, only)
    print(f"Время: {time.time() - _t:.0f} с")
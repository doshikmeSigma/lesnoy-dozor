import argparse
from shapely.geometry import mapping, shape
from shapely.ops import unary_union
from core.config import GEO, REGION_NAME
from core import geo

def main(force=False):
    rp = GEO / "region.geojson"
    dp = GEO / "districts.geojson"
    if not force and rp.exists() and dp.exists():
        print("Границы уже подготовлены, пропуск")
        return
    q = (f'[out:json][timeout:300];relation["boundary"="administrative"]'
         f'["admin_level"="4"]["name"="{REGION_NAME}"];out geom;')
    els = geo.overpass(q)["elements"]
    rel = next((e for e in els if e["type"] == "relation"), None)
    if rel is None:
        raise RuntimeError("Регион не найден в ответе Overpass")
    region_geom = geo.element_geometry(rel)
    q = (f'[out:json][timeout:900];area["name"="{REGION_NAME}"]'
         f'["boundary"="administrative"]->.r;'
         f'relation(area.r)["boundary"="administrative"]["admin_level"="6"];out geom;')
    feats, geoms = [], []
    for el in geo.overpass(q)["elements"]:
        g = geo.element_geometry(el)
        if g is None or g.is_empty:
            continue
        name = el.get("tags", {}).get("name", f"district_{el['id']}")
        f = {"type": "Feature", "properties": {"id": el["id"], "name": name},
             "geometry": mapping(g)}
        feats.append(f)
        geoms.append(g)
        geo.save_json(GEO / "districts" / f"{el['id']}.geojson", f)
    if not feats:
        raise RuntimeError("Районы не найдены в ответе Overpass")
    union = unary_union(geoms)
    if union.area > region_geom.area * 1.02:
        print(f"Контур региона дополнен районами: {region_geom.area:.3f} -> {union.area:.3f}")
        region_geom = unary_union([region_geom, union])
    region = {"type": "Feature", "properties": {"id": rel["id"], "name": REGION_NAME},
              "geometry": mapping(region_geom)}
    geo.save_json(rp, region)
    geo.save_json(dp, {"type": "FeatureCollection", "features": feats})
    print("Регион сохранён:", REGION_NAME, "районов:", len(feats))
    print("bounds:", shape(region["geometry"]).bounds)

if __name__ == "__main__":
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    _t = time.time()
    main(ap.parse_args().force)
    print(f"Время: {time.time() - _t:.0f} с")
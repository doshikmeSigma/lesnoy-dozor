import json
import time
import requests
from shapely.geometry import shape, mapping, Point, LineString, Polygon
from shapely.ops import transform as shp_transform, unary_union, polygonize
from shapely.prepared import prep
from pyproj import Transformer
from core.config import GEO, LAYERS, LOCAL_CRS

OVERPASS = [
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://ovp.dresel.systems/api-as/interpreter",
]
HEADERS = {
    "User-Agent": "LesnoyDozor/1.0 (wildfire risk web service, Irkutsk region)",
    "Accept": "application/json",
}

def _retry_after(resp, default):
    try:
        return max(default, int(float(resp.headers.get("Retry-After", "0"))))
    except (TypeError, ValueError):
        return default

def overpass(query, timeout=900, rounds=4):
    last = None
    for attempt in range(rounds):
        for url in OVERPASS:
            try:
                r = requests.post(url, data={"data": query}, headers=HEADERS, timeout=timeout)
            except requests.RequestException as e:
                last = str(e)
                time.sleep(5)
                continue
            if r.status_code == 200:
                try:
                    data = r.json()
                except ValueError:
                    last = f"{url}: ответ не JSON"
                    time.sleep(10)
                    continue
                if data.get("elements"):
                    return data
                last = f"{url}: пустой ответ"
                continue
            last = f"HTTP {r.status_code} ({url})"
            if r.status_code == 400:
                raise RuntimeError(f"Ошибка запроса Overpass: {r.text[:400]}")
            if r.status_code in (429, 406, 503, 504):
                time.sleep(_retry_after(r, 30 * (attempt + 1)))
            else:
                time.sleep(10)
        time.sleep(30 * (attempt + 1))
    raise RuntimeError(f"Overpass недоступен: {last}")

def _relation_polygon(el):
    outers, inners = [], []
    for m in el.get("members", []):
        if m.get("type") != "way" or not m.get("geometry"):
            continue
        coords = [(p["lon"], p["lat"]) for p in m["geometry"] if p]
        if len(coords) < 2:
            continue
        (inners if m.get("role") == "inner" else outers).append(LineString(coords))
    polys = list(polygonize(unary_union(outers)))
    if not polys:
        return None
    geom = unary_union(polys)
    holes = list(polygonize(unary_union(inners))) if inners else []
    if holes:
        geom = geom.difference(unary_union(holes))
    return geom

def element_geometry(el):
    t = el.get("type")
    if t == "node":
        return Point(el["lon"], el["lat"])
    if t == "way" and el.get("geometry"):
        coords = [(p["lon"], p["lat"]) for p in el["geometry"] if p]
        if len(coords) < 2:
            return None
        if len(coords) >= 4 and coords[0] == coords[-1]:
            return Polygon(coords)
        return LineString(coords)
    if t == "way" and el.get("center"):
        return Point(el["center"]["lon"], el["center"]["lat"])
    if t == "relation":
        return _relation_polygon(el)
    return None

def elements_to_features(elements):
    feats = []
    for el in elements:
        g = element_geometry(el)
        if g is None or g.is_empty:
            continue
        feats.append({"type": "Feature", "id": el.get("id"),
                      "properties": dict(el.get("tags", {})), "geometry": mapping(g)})
    return feats

def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")

def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def load_region():
    return load_json(GEO / "region.geojson")

def load_districts():
    return load_json(GEO / "districts.geojson")["features"]

def district_geoms(districts):
    return [(f["properties"]["id"], shape(f["geometry"]), f["properties"]["name"]) for f in districts]

def find_district(lon, lat, districts, prepared=None):
    pt = Point(lon, lat)
    prepared = prepared or [(i, prep(g), n) for i, g, n in district_geoms(districts)]
    for i, pg, _ in prepared:
        if pg.contains(pt):
            return i
    return None

def dedupe_settlements(feats):
    """OSM часто хранит один НП дважды: точкой и контуром. Оставляем более подробную запись."""
    kept, by_name = [], {}
    for f in sorted(feats, key=lambda f: -len(f["properties"])):
        if f["geometry"]["type"] != "Point":
            kept.append(f)
            continue
        p = f["properties"]
        name = str(p.get("name:ru") or p.get("name") or "").strip().lower().replace("ё", "е")
        lon, lat = f["geometry"]["coordinates"]
        # одноимённые ближе ~3 км — дубль; безымянные — только ближе ~200 м
        near = 0.03 if name and name != "нп" else 0.002
        same = by_name.setdefault(name, [])
        if any(abs(lat - y) < near and abs(lon - x) < near * 1.8 for x, y in same):
            continue
        same.append((lon, lat))
        kept.append(f)
    return kept

def load_layer(name, district_ids=None):
    feats = []
    base = LAYERS / name
    if district_ids:
        for d in district_ids:
            p = base / f"{d}.geojson"
            if p.exists():
                feats += load_json(p)["features"]
    elif (base / "all.geojson").exists():
        feats = load_json(base / "all.geojson")["features"]
    if name == "settlements":
        feats = dedupe_settlements(feats)
    return {"type": "FeatureCollection", "features": feats}

TO_LOCAL = Transformer.from_crs("EPSG:4326", LOCAL_CRS, always_xy=True)
TO_LL = Transformer.from_crs(LOCAL_CRS, "EPSG:4326", always_xy=True)

def geom_to_local(g):
    return shp_transform(lambda x, y, z=None: TO_LOCAL.transform(x, y), g)
from fastapi import APIRouter, HTTPException, Depends
from core.config import GEO, LAYERS
from core import geo
from backend.app import security as sec

router = APIRouter(prefix="/geo", tags=["geo"])
LAYER_NAMES = {"settlements", "roads", "rail", "power", "water", "airports", "forest"}

@router.get("/region")
def region(u=Depends(sec.current_user)):
    if not (GEO / "region.geojson").exists():
        raise HTTPException(404, "Границы не подготовлены: запустите python -m ml.s01_boundaries")
    return geo.load_region()

@router.get("/districts")
def districts(u=Depends(sec.current_user)):
    if not (GEO / "districts.geojson").exists():
        raise HTTPException(404, "Районы не подготовлены: запустите python -m ml.s01_boundaries")
    return [{"id": f["properties"]["id"], "name": f["properties"]["name"]}
            for f in geo.load_districts()]

@router.get("/districts/{did}")
def district(did: int, u=Depends(sec.current_user)):
    p = GEO / "districts" / f"{did}.geojson"
    if not p.exists():
        raise HTTPException(404, "Район не найден")
    return geo.load_json(p)

@router.get("/layers/{name}")
def layer(name: str, districts: str = "", u=Depends(sec.current_user)):
    if name not in LAYER_NAMES:
        raise HTTPException(404, "Неизвестный слой")
    if not (LAYERS / name / "all.geojson").exists():
        raise HTTPException(404, f"Слой {name} не подготовлен: запустите python -m ml.s02_osm")
    ids = [int(x) for x in districts.split(",") if x.strip()]
    return geo.load_layer(name, ids or None)
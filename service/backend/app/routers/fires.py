import io
import json
import pandas as pd
from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from core.config import FIRES
from core import geo
from backend.app import security as sec
from backend.app.db import get_db
from backend.app.routers.storage import save_user_file

router = APIRouter(prefix="/fires", tags=["fires"])

def _load(name):
    p = FIRES / f"{name}.geojson"
    if name == "points" and (FIRES / "points_enriched.geojson").exists():
        p = FIRES / "points_enriched.geojson"
    if not p.exists():
        raise HTTPException(404, "Пожары не подготовлены: запустите python -m ml.s04_fires")
    return geo.load_json(p)

def _filter(fc, start, end, exclude, districts, date_key):
    ex = {int(m) for m in exclude.split(",") if m.strip()}
    ds = {int(d) for d in districts.split(",") if d.strip()}
    out = []
    for f in fc["features"]:
        p = f["properties"]
        d = str(p.get(date_key, ""))
        if start and d < start:
            continue
        if end and d > end:
            continue
        if ex and int(d[5:7]) in ex:
            continue
        if ds and p.get("district_id") not in ds:
            continue
        out.append(f)
    return {"type": "FeatureCollection", "features": out}

def _serve(fc, fmt, save, name, user, db):
    if fmt == "csv":
        rows = [{**f["properties"],
                 "lon": f["geometry"]["coordinates"][0] if f["geometry"]["type"] == "Point" else None,
                 "lat": f["geometry"]["coordinates"][1] if f["geometry"]["type"] == "Point" else None}
                for f in fc["features"]]
        buf = io.BytesIO()
        pd.DataFrame(rows).to_csv(buf, index=False)
        data = buf.getvalue()
        if save:
            save_user_file(db, user, data, f"{name}.csv", "export")
        return StreamingResponse(io.BytesIO(data), media_type="text/csv",
                                 headers={"Content-Disposition": f'attachment; filename="{name}.csv"'})
    if save:
        save_user_file(db, user, json.dumps(fc, ensure_ascii=False).encode(), f"{name}.geojson", "export")
    return fc

@router.get("/range")
def fire_range(u=Depends(sec.current_user)):
    fc = _load("points")
    dates = [str(f["properties"].get("date", "")) for f in fc["features"] if f["properties"].get("date")]
    if not dates:
        return {"min": "", "max": ""}
    return {"min": min(dates), "max": max(dates)}

@router.get("/points")
def points(start: str = "", end: str = "", exclude: str = "", districts: str = "",
           format: str = "geojson", save: int = 0,
           user=Depends(sec.current_user), db: Session = Depends(get_db)):
    fc = _filter(_load("points"), start, end, exclude, districts, "date")
    return _serve(fc, format, save and not getattr(user, "is_guest", False), "fires_points", user, db)

@router.get("/burned")
def burned(start: str = "", end: str = "", exclude: str = "", districts: str = "",
           format: str = "geojson", save: int = 0,
           user=Depends(sec.current_user), db: Session = Depends(get_db)):
    fc = _filter(_load("burned"), start, end, exclude, districts, "date_start")
    return _serve(fc, format, save and not getattr(user, "is_guest", False), "fires_burned", user, db)
import json
import datetime as dt
from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks, Response
from fastapi.responses import FileResponse
from core.config import RASTERS, CLIMATE
from backend.app import security as sec

router = APIRouter(prefix="/rasters", tags=["rasters"])

@router.get("/relief/meta")
def relief_meta(u=Depends(sec.current_user)):
    p = RASTERS / "relief" / "meta.json"
    if not p.exists():
        raise HTTPException(404, "Рельеф не подготовлен: запустите python -m ml.s03_relief")
    return json.loads(p.read_text(encoding="utf-8"))

@router.get("/relief/{var}/{key}.png")
def relief_png(var: str, key: str):
    p = RASTERS / "relief" / var / f"{key}.png"
    if not p.exists():
        raise HTTPException(404, "Растр не найден")
    return FileResponse(p, media_type="image/png")

@router.get("/climate/meta")
def climate_meta(u=Depends(sec.current_user)):
    p = CLIMATE / "daily_meta.json"
    if not p.exists():
        raise HTTPException(404, "Суточный климат не подготовлен: запустите python -m ml.s05_climate")
    return json.loads(p.read_text(encoding="utf-8"))

@router.get("/climate/{date}/{var}.png")
def climate_png(date: str, var: str):
    import io
    from PIL import Image
    from core import grid
    p = CLIMATE / "daily" / date / f"{var}.tif"
    if not p.exists():
        raise HTTPException(404, "Растр не найден")
    arr, _ = grid.read_tif(p)
    rgba, _ = grid.colorize(arr, "generic")
    buf = io.BytesIO(); Image.fromarray(rgba, "RGBA").save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png")

def _refresh_climate():
    from core import climate
    try:
        cube = climate.update_cube(days=40)
    except Exception:
        cube = climate.load_cube()
    climate.daily_rasters(cube, n_days=30)
    (CLIMATE / "refresh.json").write_text(json.dumps({"refreshed_at": dt.datetime.now().isoformat()}), encoding="utf-8")

@router.post("/climate/refresh")
def climate_refresh(bg: BackgroundTasks, u=Depends(sec.require_user)):
    bg.add_task(_refresh_climate)
    return {"ok": True, "message": "Обновление суточных климатических данных запущено"}
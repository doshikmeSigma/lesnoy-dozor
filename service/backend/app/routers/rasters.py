import io
import json
import time
import datetime as dt
from functools import lru_cache
from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks, Response
from fastapi.responses import FileResponse
from PIL import Image
from core.config import RASTERS, CLIMATE, RES_RELIEF
from core import grid
from backend.app import security as sec

router = APIRouter(prefix="/rasters", tags=["rasters"])


@router.get("/relief/meta")
def relief_meta(u=Depends(sec.current_user)):
    p = RASTERS / "relief" / "meta.json"
    if not p.exists():
        raise HTTPException(404, "Рельеф не подготовлен: запустите python -m ml.s03_relief")
    return json.loads(p.read_text(encoding="utf-8"))


@lru_cache(maxsize=64)
def _relief_png(var, key):
    p = RASTERS / "relief" / "meta.json"
    if not p.exists():
        return None
    meta = json.loads(p.read_text(encoding="utf-8"))
    info = (meta.get("vars", {}).get(var) or {}).get(key)
    if not info:
        return None
    tr, w, h, b = grid.grid_for(info["bounds"], RES_RELIEF)
    src, str_ = grid.read_tif(RASTERS / "relief" / var / "region.tif")
    arr = grid.resample(src, str_, tr, (h, w))
    rgba, _ = grid.colorize(arr, var)
    rgba = grid.mercator_rows(rgba, b)
    buf = io.BytesIO(); Image.fromarray(rgba, "RGBA").save(buf, "PNG")
    return buf.getvalue()


@router.get("/relief/{var}/{key}.png")
def relief_png(var: str, key: str):
    data = _relief_png(var, key)
    if data is None:
        raise HTTPException(404, "Растр не найден")
    return Response(data, media_type="image/png")


@router.get("/climate/meta")
def climate_meta(u=Depends(sec.current_user)):
    p = CLIMATE / "daily_meta.json"
    if not p.exists():
        raise HTTPException(404, "Суточный климат не подготовлен: запустите python -m ml.s05_climate")
    return json.loads(p.read_text(encoding="utf-8"))


@router.get("/climate/{date}/{var}.png")
def climate_png(date: str, var: str):
    p = CLIMATE / "daily" / date / f"{var}.tif"
    if not p.exists():
        raise HTTPException(404, "Растр не найден")
    arr, _ = grid.read_tif(p)
    rgba, _ = grid.colorize(arr, "generic")
    buf = io.BytesIO(); Image.fromarray(rgba, "RGBA").save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png")


def _refresh_climate():
    from core import climate
    cube = climate.update_cube(days=40)
    climate.daily_rasters(cube, n_days=30)
    (CLIMATE / "refresh.json").write_text(json.dumps({"refreshed_at": dt.datetime.now().isoformat()}), encoding="utf-8")


def auto_refresh_climate():
    """Раз в сутки дополняет архив погоды; при ошибке повторяет через час."""
    while True:
        mark = CLIMATE / "refresh.json"
        stale = not mark.exists() or time.time() - mark.stat().st_mtime > 86400
        if stale and (CLIMATE / "cube.npz").exists():
            try:
                _refresh_climate()
            except Exception as e:
                print(f"[climate] не удалось обновить архив: {e}", flush=True)
        time.sleep(3600)


@router.post("/climate/refresh")
def climate_refresh(bg: BackgroundTasks, u=Depends(sec.require_user)):
    bg.add_task(_refresh_climate)
    return {"ok": True, "message": "Обновление суточных климатических данных запущено"}
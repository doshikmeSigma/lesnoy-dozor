import json
import uuid
from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks
from pydantic import BaseModel
from core.config import WEATHER, YANDEX_KEY, GISMETEO_KEY
from backend.app import security as sec
from backend.app.services import weather as wx

router = APIRouter(prefix="/weather", tags=["weather"])


class LoadIn(BaseModel):
    source: str = "open-meteo"
    districts: list[int] = []


@router.get("/sources")
def sources(u=Depends(sec.current_user)):
    return [{"id": "open-meteo", "name": "Open-Meteo (ICON/GFS), без ключа", "available": True},
            {"id": "met-no", "name": "MET Norway, без ключа (резерв)", "available": True},
            {"id": "auto", "name": "Авто: Open-Meteo → MET Norway", "available": True},
            {"id": "yandex", "name": "Яндекс Погода (API-ключ)", "available": bool(YANDEX_KEY)},
            {"id": "gismeteo", "name": "GIS Метео (API-ключ)", "available": bool(GISMETEO_KEY)}]


@router.post("/load")
def load(body: LoadIn, bg: BackgroundTasks, u=Depends(sec.current_user)):
    jid = uuid.uuid4().hex[:12]
    bg.add_task(wx.run_load, jid, body.source, body.districts)
    return {"job": jid}


@router.get("/jobs/{jid}")
def job(jid: str, u=Depends(sec.current_user)):
    p = WEATHER / "jobs" / f"{jid}.json"
    if not p.exists():
        raise HTTPException(404, "Задание не найдено")
    return json.loads(p.read_text(encoding="utf-8"))


@router.get("/latest")
def latest(u=Depends(sec.current_user)):
    p = WEATHER / "latest.json"
    if not p.exists():
        raise HTTPException(404, "Прогноз погоды ещё не загружен")
    return json.loads(p.read_text(encoding="utf-8"))
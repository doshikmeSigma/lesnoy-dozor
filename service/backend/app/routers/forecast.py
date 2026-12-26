import datetime as dt
import json
import uuid
from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session
from core.config import WEATHER, RISK, RES_RISK
from core import geo
from backend.app import security as sec
from backend.app.db import get_db
from backend.app.services import risk, explain
from backend.app.routers.storage import save_user_file

router = APIRouter(prefix="/forecast", tags=["forecast"])


class RunIn(BaseModel):
    horizon: int = 24
    model: str = "cat"
    districts: list[int] = []
    res: float | None = None
    base_date: str | None = None
    hindcast: bool = False


@router.post("/run")
def run(body: RunIn, bg: BackgroundTasks, u=Depends(sec.current_user)):
    if body.horizon not in (24, 48, 72):
        raise HTTPException(400, "Период прогноза: 24, 48 или 72 часа")
    if body.model != "cat":
        raise HTTPException(400, "Доступна одна модель: cat (CatBoost)")
    if body.hindcast:
        if not body.base_date:
            raise HTTPException(400, "Режим проверки: укажите дату базы прогноза")
        try:
            base = dt.date.fromisoformat(body.base_date)
        except ValueError:
            raise HTTPException(400, "Дата базы должна быть в формате ГГГГ-ММ-ДД")
        if base >= dt.date.today():
            raise HTTPException(400, "Режим проверки: дата базы должна быть в прошлом")
    else:
        p = WEATHER / "latest.json"
        if not p.exists():
            raise HTTPException(400, "Сначала загрузите прогноз погоды")
        meta = json.loads(p.read_text(encoding="utf-8"))
        if dt.datetime.fromisoformat(meta["loaded_at"]) < dt.datetime.now() - dt.timedelta(hours=12):
            raise HTTPException(400, "Прогноз погоды устарел — загрузите данные заново")
        all_ids = [f["properties"]["id"] for f in geo.load_districts()]
        ids = body.districts or all_ids
        missing = [d for d in ids if str(d) not in meta["districts"]]
        if missing:
            raise HTTPException(400, "Прогноз погоды не покрывает выбранные районы — загрузите его для этих районов")
    all_ids = [f["properties"]["id"] for f in geo.load_districts()]
    ids = body.districts or all_ids
    res = body.res or RES_RISK
    note = None
    if len(ids) > 3 and res < 0.0027:
        res = 0.0045
        note = "Для >3 районов разрешение снижено до 500 м, чтобы расчёт был реальным по времени"
    jid = uuid.uuid4().hex[:12]
    bg.add_task(risk.run_risk, jid, body.horizon, "cat", ids, res, body.base_date, body.hindcast)
    return {"job": jid, "res": res, "districts": ids, "note": note, "hindcast": body.hindcast}


@router.get("/jobs/{jid}")
def job(jid: str, u=Depends(sec.current_user)):
    p = RISK / "jobs" / f"{jid}.json"
    if not p.exists():
        raise HTTPException(404, "Задание не найдено")
    return json.loads(p.read_text(encoding="utf-8"))


@router.get("/jobs/{jid}/explain")
def why(jid: str, lon: float, lat: float, u=Depends(sec.current_user)):
    return explain.explain(jid, lon, lat) or {"prob": None, "factors": []}


@router.get("/jobs")
def jobs(u=Depends(sec.current_user)):
    out = []
    for p in sorted((RISK / "jobs").glob("*.json"), reverse=True)[:50]:
        j = json.loads(p.read_text(encoding="utf-8"))
        out.append({k: j.get(k) for k in ("id", "status", "horizon", "model", "created", "progress", "hindcast")})
    return out


@router.get("/jobs/{jid}/png/{did}")
def png(jid: str, did: int):
    p = RISK / "jobs" / jid / f"{did}.png"
    if not p.exists():
        raise HTTPException(404, "Карта риска не найдена")
    return FileResponse(p, media_type="image/png")


@router.get("/jobs/{jid}/tif/{did}")
def tif(jid: str, did: int, save: int = 0,
        user=Depends(sec.current_user), db: Session = Depends(get_db)):
    p = RISK / "jobs" / jid / f"{did}.tif"
    if not p.exists():
        raise HTTPException(404, "Растр риска не найден")
    if save and not getattr(user, "is_guest", False):
        save_user_file(db, user, p.read_bytes(), f"risk_{jid}_{did}.tif", "risk")
    return FileResponse(p, media_type="image/tiff", filename=f"risk_{jid}_{did}.tif")
import base64
import datetime as dt
import io
import json
from pathlib import Path
from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session
from PIL import Image
import rasterio
from core.config import STORAGE, RISK, ARTIFACTS
from backend.app import security as sec
from backend.app.db import get_db
from backend.app.models import File

router = APIRouter(prefix="/storage", tags=["storage"])


def save_user_file(db, user, data: bytes, name: str, kind: str):
    name = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name)[:80]
    d = STORAGE / str(user.id)
    d.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    p = d / f"{stamp}_{name}"
    p.write_bytes(data)
    rec = File(user_id=user.id, name=p.name, kind=kind, path=str(p), size=len(data))
    db.add(rec); db.commit(); db.refresh(rec)
    return rec


def _own(fid, user, db):
    rec = db.get(File, fid)
    if not rec or rec.user_id != user.id:
        raise HTTPException(404, "Файл не найден")
    return rec


@router.get("/files")
def files(user=Depends(sec.require_user), db: Session = Depends(get_db)):
    rows = db.query(File).filter(File.user_id == user.id).order_by(File.id.desc()).all()
    return [{"id": r.id, "name": r.name, "kind": r.kind, "size": r.size, "path": r.path,
             "created": r.created_at.isoformat()} for r in rows]


@router.get("/files/{fid}/download")
def download(fid: int, user=Depends(sec.require_user), db: Session = Depends(get_db)):
    rec = _own(fid, user, db)
    return FileResponse(rec.path, filename=rec.name)


@router.delete("/files/{fid}")
def delete(fid: int, user=Depends(sec.require_user), db: Session = Depends(get_db)):
    rec = _own(fid, user, db)
    Path(rec.path).unlink(missing_ok=True)
    db.delete(rec); db.commit()
    return {"ok": True}


class ReportIn(BaseModel):
    name: str = "map_report"
    format: str = "jpeg"
    data_url: str = ""
    meta: dict | None = None
    job: str = ""


def _latest_job(jid):
    """Указанный расчёт или самый свежий готовый."""
    d = RISK / "jobs"
    paths = [d / f"{jid}.json"] if jid else sorted(d.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in paths:
        if p.exists():
            j = json.loads(p.read_text(encoding="utf-8"))
            if j.get("status") == "done":
                return j
    return None


def _risk_tif(job):
    """Все районы расчёта одним GeoTIFF."""
    d = RISK / "jobs" / job["id"]
    tifs = sorted(d.glob("*.tif"))
    if len(tifs) < 2:
        return tifs[0].read_bytes() if tifs else None
    from rasterio.io import MemoryFile
    from rasterio.merge import merge
    sources = [rasterio.open(p) for p in tifs]
    try:
        arr, transform = merge(sources)
        meta = {**sources[0].profile, "height": arr.shape[1], "width": arr.shape[2], "transform": transform}
        with MemoryFile() as mem:
            with mem.open(**meta) as dst:
                dst.write(arr)
            return mem.read()
    finally:
        for s in sources:
            s.close()


@router.post("/report")
def report(body: ReportIn, user=Depends(sec.require_user), db: Session = Depends(get_db)):
    fmt = body.format.lower()
    if fmt == "json":
        metrics = None
        mp = ARTIFACTS / "metrics.json"
        if mp.exists():
            metrics = json.loads(mp.read_text(encoding="utf-8"))
        obj = {"name": body.name, "created": dt.datetime.now().isoformat(),
               "meta": body.meta or {}, "metrics": metrics}
        job = _latest_job(body.job)
        obj["forecast"] = {**job["result"], "job": job["id"]} if job else None
        rec = save_user_file(db, user, json.dumps(obj, ensure_ascii=False, indent=1).encode("utf-8"),
                             body.name + ".json", "report")
        return {"ok": True, "id": rec.id, "name": rec.name, "path": rec.path,
                "url": f"/api/storage/files/{rec.id}/download"}
    if fmt in ("geotiff", "tiff", "tif"):
        job = _latest_job(body.job)
        data = _risk_tif(job) if job else None
        if not data:
            raise HTTPException(400, "Сначала постройте прогнозную карту, затем скачайте GeoTIFF")
        rec = save_user_file(db, user, data, body.name + ".tif", "risk")
        return {"ok": True, "id": rec.id, "name": rec.name, "path": rec.path,
                "url": f"/api/storage/files/{rec.id}/download"}
    try:
        raw = base64.b64decode(body.data_url.split(",", 1)[1])
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Некорректный снимок карты")
    if fmt == "pdf":
        import img2pdf
        buf = io.BytesIO(); img.save(buf, "PNG")
        rec = save_user_file(db, user, img2pdf.convert(buf.getvalue()), body.name + ".pdf", "report")
    else:
        buf = io.BytesIO(); img.save(buf, "JPEG", quality=90)
        rec = save_user_file(db, user, buf.getvalue(), body.name + ".jpg", "report")
    return {"ok": True, "id": rec.id, "name": rec.name, "path": rec.path,
            "url": f"/api/storage/files/{rec.id}/download"}
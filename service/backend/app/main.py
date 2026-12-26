import threading
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware
from core.config import SECRET_KEY, ROOT, ensure_dirs
from backend.app.db import Base, engine
from backend.app.routers import auth, geo, rasters, fires, weather, forecast, storage, info

app = FastAPI(title="Лесной дозор — оценка и прогноз пожароопасности", version="1.0.0")
app.add_middleware(SessionMiddleware, secret_key=SECRET_KEY, same_site="lax", max_age=7 * 86400)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])

for r in (auth, geo, rasters, fires, weather, forecast, storage, info):
    app.include_router(r.router, prefix="/api")

@app.on_event("startup")
def startup():
    ensure_dirs()
    Base.metadata.create_all(engine)
    threading.Thread(target=rasters.auto_refresh_climate, daemon=True).start()

@app.get("/api/health")
def health():
    return {"ok": True, "service": "lesnoy-dozor"}

FRONT = ROOT / "frontend"
if FRONT.exists():
    app.mount("/", StaticFiles(directory=str(FRONT), html=True), name="frontend")
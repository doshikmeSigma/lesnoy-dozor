import os
from pathlib import Path
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel

HORIZON = int(os.getenv("HORIZON", "24"))
ART = Path(os.getenv("LD_ARTIFACTS_DIR", Path(__file__).resolve().parents[1] / "ml" / "artifacts"))
MODELS = {}
mpath = ART / f"model_{HORIZON}_cat.joblib"
if mpath.exists():
    MODELS["cat"] = joblib.load(mpath)

app = FastAPI(title=f"Лесной дозор — прогноз {HORIZON} ч")


class Req(BaseModel):
    model: str = "cat"
    features: list[list[float]]


@app.get("/health")
def health():
    return {"horizon": HORIZON, "models": list(MODELS)}


@app.post("/predict")
def predict(req: Req):
    if req.model != "cat":
        raise HTTPException(400, "Доступна одна модель: cat (CatBoost)")
    if "cat" not in MODELS:
        raise HTTPException(503, f"Модель для {HORIZON} ч не загружена")
    if len(req.features) > 200_000:
        raise HTTPException(413, "Слишком большой батч (максимум 200000 строк)")
    X = np.asarray(req.features, dtype=np.float32)
    prob = MODELS["cat"].predict_proba(X)[:, 1]
    return {"horizon": HORIZON, "model": "cat", "prob": prob.tolist()}


@app.post("/predict_bin")
async def predict_bin(request: Request, model: str = "cat", n: int = 0, p: int = 0):
    if model != "cat":
        raise HTTPException(400, "Доступна одна модель: cat (CatBoost)")
    if "cat" not in MODELS:
        raise HTTPException(503, f"Модель для {HORIZON} ч не загружена")
    if n <= 0 or p <= 0 or n > 200_000:
        raise HTTPException(413, "Батч: от 1 до 200000 строк")
    body = await request.body()
    if len(body) != n * p * 4:
        raise HTTPException(400, "Тело: ожидается n*p чисел float32")
    X = np.frombuffer(body, dtype="<f4").reshape(n, p)
    prob = MODELS["cat"].predict_proba(X)[:, 1].astype("<f4")
    return Response(content=prob.tobytes(), media_type="application/octet-stream")
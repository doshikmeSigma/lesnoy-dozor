import os
from pathlib import Path
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

HORIZON = int(os.getenv("HORIZON", "24"))
ART = Path(os.getenv("LD_ARTIFACTS_DIR", Path(__file__).resolve().parents[1] / "ml" / "artifacts"))
MODELS = {}
p = ART / f"model_{HORIZON}_gb.joblib"
if p.exists():
    MODELS["gb"] = joblib.load(p)

app = FastAPI(title=f"Лесной дозор — прогноз {HORIZON} ч")


class Req(BaseModel):
    model: str = "gb"
    features: list[list[float]]


@app.get("/health")
def health():
    return {"horizon": HORIZON, "models": list(MODELS)}


@app.post("/predict")
def predict(req: Req):
    if req.model != "gb":
        raise HTTPException(400, "Доступна одна модель: gb (градиентный бустинг)")
    if "gb" not in MODELS:
        raise HTTPException(503, f"Модель для {HORIZON} ч не загружена")
    if len(req.features) > 200_000:
        raise HTTPException(413, "Слишком большой батч (максимум 200000 строк)")
    X = np.asarray(req.features, dtype=np.float32)
    prob = MODELS["gb"].predict_proba(X)[:, 1]
    return {"horizon": HORIZON, "model": "gb", "prob": prob.tolist()}
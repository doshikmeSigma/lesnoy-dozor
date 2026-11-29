from pathlib import Path
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from functools import lru_cache
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
FRONTEND = BASE.parent / "frontend" / "dist"

app = FastAPI(title="Лесной дозор API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

cells = pd.read_csv(DATA / "cells.csv", parse_dates=["date"])
cells["date_str"] = cells.date.dt.strftime("%Y-%m-%d")
meta = json.loads((DATA / "meta.json").read_text())
dates = json.loads((DATA / "dates.json").read_text())
backtest = json.loads((DATA / "backtest.json").read_text())
dataset = json.loads((DATA / "dataset.json").read_text())
FEATURES = json.loads((BASE / "models" / "feature_columns_v4.json").read_text())
MODELS = [lgb.Booster(model_file=str(p)) for p in sorted((BASE / "models").glob("model_v4_*.txt"))]
if not MODELS:
    raise RuntimeError("Не найдены модели model_v4_*.txt")

STARTER_CANDIDATES = [
    BASE.parents[1] / "ml_consult" / "starter" / "data" / "starter_v4.csv",
    BASE.parents[1] / "02_training" / "data" / "starter_v4.csv",
    BASE.parents[2] / "02_training" / "data" / "starter_v4.csv",
]
STARTER = next((p for p in STARTER_CANDIDATES if p.exists()), STARTER_CANDIDATES[0])


@lru_cache(maxsize=1)
def feature_rows():
    if not STARTER.exists():
        raise RuntimeError("starter_v4.csv не найден")
    frame = pd.read_csv(STARTER, low_memory=False, parse_dates=["date"])
    for col, levels in FEATURES["category_levels"].items():
        frame[col] = pd.Categorical(frame[col].astype(str), categories=levels)
    return frame


def safe_int(x, default=0):
    return int(x) if pd.notna(x) else default


def row_payload(r):
    return {
        "cell_x": int(r.cell_x), "cell_y": int(r.cell_y),
        "lat": float(r.lat), "lon": float(r.lon),
        "prob": round(float(r.prob), 4),
        "prob_cal": round(float(r.prob_cal), 4) if pd.notna(r.prob_cal) else None,
        "risk_level": int(r.risk_level),
        "label": int(r.label), "label_text": r.label_text,
        "area_sum": round(float(r.area_sum), 1), "is_large": int(r.is_large),
        "lesnichestvo": r.lesnichestvo, "aviation_zone": r.aviation_zone,
        "n_fire_7d": safe_int(r.n_fire_7d),
        "n_fire_14d": safe_int(r.n_fire_14d),
        "isdm_cand_10km_7d": safe_int(r.isdm_cand_10km_7d),
        "days_since_rain": safe_int(r.days_since_rain),
        "days_since_fire_5km": safe_int(r.days_since_fire_5km),
        "fire_prev_dist_30d": round(float(r.fire_prev_dist_30d), 1) if pd.notna(r.fire_prev_dist_30d) else None,
        "vpd_kpa": round(float(r.vpd_kpa), 2) if pd.notna(r.vpd_kpa) else None,
        "wind_ms": round(float(r.wind_ms), 1) if pd.notna(r.wind_ms) else None,
        "temperature_2m_mean": round(float(r.temperature_2m_mean), 1) if pd.notna(r.temperature_2m_mean) else None,
        "precip_7d": round(float(r.precip_7d), 1) if pd.notna(r.precip_7d) else None,
        "nesterov": round(float(r.nesterov), 0) if pd.notna(r.nesterov) else None,
        "kpo_class": safe_int(r.kpo_class),
        "region_fire_7d": safe_int(r.region_fire_7d),
        "region_fire_7d_ratio": round(float(r.region_fire_7d_ratio), 2) if pd.notna(r.region_fire_7d_ratio) else None,
        "n_fire_pre2021_10km": safe_int(r.n_fire_pre2021_10km),
        "dist_large_fire_pre2021": round(float(r.dist_large_fire_pre2021), 1) if pd.notna(r.dist_large_fire_pre2021) else None,
        "settlement_dist_mean_10km_pre2021": round(float(r.settlement_dist_mean_10km_pre2021), 1) if pd.notna(r.settlement_dist_mean_10km_pre2021) else None,
        "cum_precip_anom": round(float(r.cum_precip_anom), 0) if pd.notna(r.cum_precip_anom) else None,
        "explanation": r.explanation,
        "recommended_action": r.recommended_action,
    }


@app.get("/api/health")
def health():
    return {"ok": True, "rows": len(cells), "dates": int(cells.date.nunique())}


@app.get("/api/meta")
def get_meta():
    return {**meta, "dataset": dataset}


@app.get("/api/dates")
def get_dates():
    return {"dates": dates}


@app.get("/api/risk")
def get_risk(date: str = Query(...)):
    sub = cells[cells.date_str == date]
    if sub.empty:
        raise HTTPException(404, f"Нет данных на {date}")
    return {"date": date, "count": len(sub), "cells": [row_payload(r) for _, r in sub.iterrows()]}


@app.get("/api/alerts")
def get_alerts(date: str = Query(...), limit: int = Query(20, ge=1, le=100)):
    sub = cells[cells.date_str == date].sort_values("prob", ascending=False).head(limit)
    if sub.empty:
        raise HTTPException(404, f"Нет данных на {date}")
    return {"date": date, "alerts": [row_payload(r) for _, r in sub.iterrows()]}


@app.get("/api/predict")
def predict(cell_x: int = Query(...), cell_y: int = Query(...), date: str = Query(...)):
    frame = feature_rows()
    row = frame[(frame.cell_x == cell_x) & (frame.cell_y == cell_y) & (frame.date == pd.Timestamp(date))]
    if row.empty:
        raise HTTPException(404, "Нет такой клетки и даты в тестовой выборке")
    x = row[FEATURES["features"]]
    prob = float(np.mean([model.predict(x)[0] for model in MODELS]))
    stored = cells[(cells.cell_x == cell_x) & (cells.cell_y == cell_y) & (cells.date_str == date)]
    return {
        "cell_x": cell_x,
        "cell_y": cell_y,
        "date": date,
        "prob_model": round(prob, 4),
        "prob_stored": round(float(stored.prob.iloc[0]), 4) if len(stored) else None,
        "model": f"v4 ensemble ({len(MODELS)} models)",
        "features": len(FEATURES["features"]),
        "label": int(row.label.iloc[0]),
    }


@app.get("/api/backtest")
def get_backtest():
    return backtest


@app.get("/api/dataset")
def get_dataset():
    return dataset


if FRONTEND.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND), html=True), name="frontend")

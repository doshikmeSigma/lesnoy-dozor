"""Минимальный оркестратор: данные → модель → решение → объяснение → публикация.

Это скелет для демо. Он не обучает модель, а показывает, как ежедневный
пайплайн собирает прогнозы, выбирает алерты и пишет run log.
"""
import json, time, sys
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
CONFIG = {
    "top_k": 20,
    "levels": [1, 2, 3, 4, 5],
}

def stage_check_inputs():
    required = [
        BASE / "artifacts_v4/test_predictions_2025.csv",
        BASE / "data/starter_v4.csv",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Нет входных файлов: {missing}")
    return {"files": len(required)}

def stage_load(date):
    pred = pd.read_csv(BASE / "artifacts_v4/test_predictions_2025.csv", parse_dates=["date"])
    pred = pred[pred.date == pd.Timestamp(date)].copy()
    feats = pd.read_csv(BASE / "data/starter_v4.csv", low_memory=False, parse_dates=["date"])
    feats = feats[feats.date == pd.Timestamp(date)].copy()
    cols = ["cell_x", "cell_y", "date", "n_fire_7d", "isdm_cand_10km_7d", "days_since_rain",
            "days_since_fire_5km", "fire_prev_dist_30d", "vpd_kpa", "temperature_2m_mean",
            "region_fire_7d", "lesnichestvo_near"]
    df = pred.merge(feats[cols], on=["cell_x", "cell_y", "date"], how="left")
    return df

def stage_decide(df):
    df = df.sort_values("prob", ascending=False).copy()
    # честный ранг внутри дня, как в MVP; не пороги «на глаз»
    df["risk_level"] = df.prob.rank(pct=True, method="first").mul(5).apply(np.ceil).clip(1, 5).astype(int)
    alerts = df.head(CONFIG["top_k"]).copy()
    return alerts

def explain(row):
    parts = [f"риск {row.prob * 100:.0f} из 100"]
    if pd.notna(row.get("days_since_fire_5km")) and row.days_since_fire_5km <= 7:
        parts.append(f"пожар в 5 км {int(row.days_since_fire_5km)} дн. назад")
    if pd.notna(row.get("n_fire_7d")) and row.n_fire_7d > 0:
        parts.append(f"рядом {int(row.n_fire_7d)} прошлых пожаров за 7 дней")
    if pd.notna(row.get("isdm_cand_10km_7d")) and row.isdm_cand_10km_7d > 0:
        parts.append(f"термоаномалий ИСДМ за 7 дней: {int(row.isdm_cand_10km_7d)}")
    if pd.notna(row.get("days_since_rain")):
        parts.append(f"без осадков {int(row.days_since_rain)} дн.")
    if pd.notna(row.get("vpd_kpa")):
        parts.append(f"VPD {row.vpd_kpa:.1f} кПа")
    return "; ".join(parts)

def stage_explain(alerts):
    alerts["explanation"] = alerts.apply(explain, axis=1)
    return alerts

def stage_publish(alerts, date):
    out = BASE / "artifacts_v4" / f"alerts_{date}.csv"
    alerts.to_csv(out, index=False)
    return out

def run(date):
    t0 = time.time()
    log = {"date": date, "status": "started", "stages": {}}
    try:
        log["stages"]["check_inputs"] = stage_check_inputs()
        df = stage_load(date)
        log["stages"]["load"] = {"rows": len(df)}
        if len(df) == 0:
            raise ValueError(f"Нет прогнозов на {date}")
        alerts = stage_decide(df)
        log["stages"]["decide"] = {"alerts": len(alerts), "max_prob": float(alerts.prob.max())}
        alerts = stage_explain(alerts)
        log["stages"]["explain"] = {"explained": int(alerts.explanation.notna().sum())}
        out = stage_publish(alerts, date)
        log["stages"]["publish"] = {"path": str(out)}
        log["status"] = "ok"
    except Exception as e:
        log["status"] = "failed"
        log["error"] = str(e)
    log["duration_sec"] = round(time.time() - t0, 2)
    (BASE / "artifacts_v4" / "run_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1))
    print(json.dumps(log, ensure_ascii=False, indent=1))
    return log

if __name__ == "__main__":
    date = sys.argv[1] if len(sys.argv) > 1 else "2025-06-24"
    run(date)

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
STARTER = ROOT / "ml_consult" / "starter"
if not STARTER.exists():
    STARTER = ROOT / "02_training"
OUT = Path(__file__).resolve().parents[1] / "data"
OUT.mkdir(parents=True, exist_ok=True)

pred = pd.read_csv(STARTER / "artifacts_v4/test_predictions_2025.csv", parse_dates=["date"])
feat = pd.read_csv(STARTER / "data/starter_v4.csv", low_memory=False, parse_dates=["date"])
keep = ["cell_x", "cell_y", "date", "cell_lat", "cell_lon", "lesnichestvo_near", "aviation_zone_near",
        "n_fire_7d", "n_fire_14d", "isdm_cand_10km_7d", "days_since_rain", "vpd_kpa", "wind_ms",
        "temperature_2m_mean", "precip_7d", "dry_days_7d", "soil_moisture_0_to_7cm_mean",
        "nesterov", "kpo_class", "days_since_fire_5km", "fire_prev_dist_30d",
        "region_fire_7d", "region_fire_7d_ratio", "n_fire_pre2021_10km",
        "dist_large_fire_pre2021", "settlement_dist_mean_10km_pre2021", "cum_precip_anom"]
df = pred.merge(feat[keep], on=["cell_x", "cell_y", "date"], how="left")
df = df.rename(columns={"cell_lat": "lat", "cell_lon": "lon", "lesnichestvo_near": "lesnichestvo",
                        "aviation_zone_near": "aviation_zone"})
df["risk_level"] = df.groupby("date")["prob"].rank(pct=True, method="first").mul(5).apply(np.ceil).clip(1, 5).astype(int)


def drivers(r):
    out = []
    if pd.notna(r.days_since_fire_5km) and r.days_since_fire_5km <= 7:
        out.append(f"Пожар в 5 км {int(r.days_since_fire_5km)} дн. назад")
    if pd.notna(r.fire_prev_dist_30d) and r.fire_prev_dist_30d <= 10:
        out.append(f"Очаг в {r.fire_prev_dist_30d:.0f} км за 30 дней")
    if pd.notna(r.n_fire_7d) and r.n_fire_7d >= 1:
        out.append(f"Пожары в 10 км: {int(r.n_fire_7d)} за 7 дней")
    if pd.notna(r.isdm_cand_10km_7d) and r.isdm_cand_10km_7d >= 1:
        out.append(f"Термоаномалии ИСДМ: {int(r.isdm_cand_10km_7d)} за 7 дней")
    if pd.notna(r.cum_precip_anom) and r.cum_precip_anom <= -20:
        out.append(f"Дефицит осадков с апреля: {abs(r.cum_precip_anom):.0f} мм")
    if pd.notna(r.days_since_rain) and r.days_since_rain >= 4:
        out.append(f"Без осадков {int(r.days_since_rain)} дн.")
    if pd.notna(r.vpd_kpa) and r.vpd_kpa >= 1.0:
        out.append(f"Высокий VPD: {r.vpd_kpa:.1f} кПа")
    if pd.notna(r.wind_ms) and r.wind_ms >= 4:
        out.append(f"Ветер {r.wind_ms:.1f} м/с")
    if pd.notna(r.temperature_2m_mean) and r.temperature_2m_mean >= 20:
        out.append(f"Тепло: {r.temperature_2m_mean:.0f} °C")
    if pd.notna(r.settlement_dist_mean_10km_pre2021) and r.settlement_dist_mean_10km_pre2021 <= 10:
        out.append("Близко к освоенной территории")
    if not out:
        out.append("Сезон, топливо и историческая активность")
    return out[:3]


ACTIONS = {
    5: "Предупредить силы и проверить очаг в первую очередь",
    4: "Усилить патруль и держать силы в готовности",
    3: "Плановый патруль, наблюдение за погодой",
    2: "Фоновое наблюдение",
    1: "Обычный режим",
}
df["drivers"] = df.apply(drivers, axis=1)
df["explanation"] = df.drivers.apply(lambda x: "; ".join(x))
df["recommended_action"] = df.risk_level.map(ACTIONS)
df["label_text"] = df.label.map({1: "пожар", 0: "без пожара"})
df["area_sum"] = df.area_sum.fillna(0)
cols = ["date", "cell_x", "cell_y", "lat", "lon", "prob", "prob_cal", "risk_level", "label", "label_text",
        "area_sum", "is_large", "lesnichestvo", "aviation_zone", "n_fire_7d", "n_fire_14d",
        "isdm_cand_10km_7d", "days_since_rain", "days_since_fire_5km", "fire_prev_dist_30d",
        "vpd_kpa", "wind_ms", "temperature_2m_mean", "precip_7d", "dry_days_7d",
        "soil_moisture_0_to_7cm_mean", "nesterov", "kpo_class", "region_fire_7d", "region_fire_7d_ratio",
        "n_fire_pre2021_10km", "dist_large_fire_pre2021", "settlement_dist_mean_10km_pre2021",
        "cum_precip_anom", "explanation", "recommended_action"]
df[cols].to_csv(OUT / "cells.csv", index=False)

dates = (df.groupby(df.date.dt.strftime("%Y-%m-%d"))
         .agg(rows=("prob", "size"), positives=("label", "sum"), max_prob=("prob", "max"))
         .reset_index().rename(columns={"date": "date"}).sort_values("date"))
dates.to_json(OUT / "dates.json", orient="records", force_ascii=False, indent=1)

metrics = json.loads((STARTER / "artifacts_v4/metrics.json").read_text())
gains = pd.read_csv(STARTER / "artifacts_v4/gains_ui.csv").to_dict(orient="records")
importance = pd.read_csv(STARTER / "artifacts_v4/importance.csv").head(12).to_dict(orient="records")
model_compare = [
    {"name": "v1 baseline", "target": "пожар в клетке", "roc": 0.827, "pr": 0.561,
     "top30": "70% поз / 58% площади"},
    {"name": "v2 improved", "target": "пожар в клетке", "roc": 0.846, "pr": 0.619,
     "top30": "74% поз / 56% площади"},
    {"name": "v3 spatial/climate", "target": "пожар в клетке", "roc": 0.857, "pr": 0.649,
     "top30": "76% поз / 59% площади"},
    {"name": "v4 ensemble", "target": "пожар в клетке", "roc": 0.864, "pr": 0.664,
     "top30": "77% поз / 64% площади"},
    {"name": "large-fire v4", "target": "крупный пожар", "roc": 0.823, "pr": 0.189,
     "top30": "77% крупных / 72% площади"},
    {"name": "triage v4", "target": "крупный из очагов", "roc": 0.847, "pr": 0.350,
     "top30": "80% крупных / 73% площади"},
]
backtest = {
    "test": metrics["test"],
    "val": metrics["val"],
    "gains": gains,
    "models": model_compare,
    "importance": importance,
    "calibration": metrics["calibration"],
    "spatial_cv": metrics["spatial_cv"],
}
(OUT / "backtest.json").write_text(json.dumps(backtest, ensure_ascii=False, indent=1))

dataset = {
    "region": "Иркутская область",
    "period": "2021–2025",
    "rows": 19218,
    "positives": 3203,
    "negatives": 16015,
    "features": 140,
    "split": {"train": "2021–2023", "val": "2024", "test": "2025"},
    "sources": [
        {"name": "1-ЛО", "role": "метки пожаров, координаты, даты, площадь", "rows": 8489},
        {"name": "ИСДМ-Рослесхоз", "role": "термоаномалии, плотность, hard negatives", "rows": 9980},
        {"name": "Open-Meteo ERA5 archive", "role": "дневная погода: T, RH, ветер, осадки, влажность почвы", "points": 12},
        {"name": "Производные", "role": "Нестеров, КПО, VPD, история пожаров, региональная активность, климатология", "count": "~70"},
    ],
    "excluded": [
        "итоговая площадь и силы как признаки",
        "причина пожара и время ликвидации",
        "расстояние до собственного пожара",
        "техногенные объекты и «не обнаружен» из ИСДМ как пожары",
        "2025 как неполный сезон: только тест",
    ],
    "limitations": [
        "1-ЛО — зарегистрированные пожары, а не все возгорания",
        "погода — наблюдённая ERA5 и включает день D: это nowcast, а не честный 24-часовой прогноз",
        "разрешение погоды ~50–100 км, не 1 км",
        "нет land cover, DEM и дорог; только прокси по историческим пожарам",
        "case-control 1:5, абсолютные вероятности не калиброваны",
        "spatial CV PR-AUC 0,586 ниже time-split 0,664 — часть качества держится на знакомых территориях",
    ],
}
(OUT / "dataset.json").write_text(json.dumps(dataset, ensure_ascii=False, indent=1))

meta = {
    "product": "Лесной дозор",
    "subtitle": "Прогноз риска пожаров и очередь очагов для диспетчера",
    "region": "Иркутская область",
    "period": "2021–2025",
    "default_date": dates.sort_values(["positives", "max_prob"], ascending=False).iloc[0]["date"],
    "rows": len(df),
    "dates": int(df.date.nunique()),
    "model": "LightGBM v4 ensemble",
    "model_detail": "3 конфигурации × 3 seed",
    "features": 140,
    "spatial_cv_pr": round(metrics["spatial_cv"]["mean_pr_auc"], 3),
    "calibration_ece": round(metrics["calibration"]["ece_isotonic"], 3),
}
(OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
print("cells", len(df), "dates", df.date.nunique(), "default", meta["default_date"])
print("risk levels", df.risk_level.value_counts().sort_index().to_dict())
print("test", {k: round(v, 3) for k, v in metrics["test"].items() if isinstance(v, float)})

import json
from fastapi import APIRouter, Depends
from core.config import ARTIFACTS, FIRES, CLIMATE, GEO
from core import geo
from backend.app import security as sec

router = APIRouter(prefix="/info", tags=["info"])


@router.get("/data")
def data_info(u=Depends(sec.current_user)):
    fires = geo.load_json(FIRES / "points.geojson")["features"] if (FIRES / "points.geojson").exists() else []
    districts = geo.load_districts() if (GEO / "districts.geojson").exists() else []
    cube_meta = {}
    if (CLIMATE / "cube.npz").exists():
        import numpy as np
        with np.load(CLIMATE / "cube.npz") as z:
            cube_meta = {"start": str(z["dates"][0]), "end": str(z["dates"][-1]),
                         "points": int(z["tmean"].shape[1])}
    return {
        "sections": [
            {"title": "Точки инициации пожаров", "text": "Реестр 1-ЛО Иркутской области 2016–2025 (service/seed). Атрибуты: дата, координаты, площадь, лесничество, зона авиаохраны, расстояния до НП/дорог/водоёмов, рельеф."},
            {"title": "Полигоны выгорания", "text": "Аппроксимация кругом равной площади по фактической площади пожара (периметры в реестре отсутствуют)."},
            {"title": "Климат", "text": "NASA POWER (MERRA-2), суточные значения на сетке 0.5°: температура средняя/максимальная, осадки, ветер макс/средний. Куб пополняется ежедневно."},
            {"title": "Рельеф", "text": "SRTM 30 м (AWS elevation tiles): высота, уклон, экспозиция; для карты агрегирован до 300 м и разрезан по районам."},
            {"title": "Векторные слои", "text": "OSM (Overpass): населённые пункты с численностью, дороги по классам, гидрография, аэропорты, ЛЭП, железные дороги, лес; разрезаны по районам."},
            {"title": "Топливо", "text": "ESA WorldCover 2021 v200 (10 м): доли леса/кустарника, трав и болот в радиусе 1 км."},
            {"title": "Прогноз погоды", "text": "Open-Meteo (без ключа) и MET Norway (резерв), Яндекс Погода / GIS Метео (по ключу). Растеризация IDW; ветер в м/с."},
        ],
        "stats": {"fires": len(fires), "districts": len(districts), "climate": cube_meta},
    }


@router.get("/methods")
def methods_info(u=Depends(sec.current_user)):
    metrics = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8")) if (ARTIFACTS / "metrics.json").exists() else None
    return {
        "description": [
            "Градиентный бустинг CatBoost (CatBoostClassifier) обучен раздельно на горизонты 24, 48 и 72 часа; 35 признаков.",
            "Признаки: расстояния до НП/дорог/воды/ЛЭП/ж/д/кромки леса, рельеф, природная зона, климатические агрегаты, история пожаров 1-ЛО и ИСДМ (строго до date_base), доли топлива ESA WorldCover в радиусе 1 км.",
            "Негативы пересэмплируются под каждый горизонт: жёсткие точки в 1.5–15 км от пожара в тот же день плюс случайное заполнение; внутри окна (база, цель] нет пожара в радиусе 1 км; баланс 1:1; типы негативов помечены.",
            "Изотоническая калибровка; протокол A — на val поверх замороженной модели (опция B: cv=3 на train+val). Тестовый год не участвует в отборе. Отбор конфигурации — по PR-AUC spatial CV (блоки 100×100 км).",
            "Приоритет — баланс precision/recall: рабочий порог максимизирует F1 и выбирается на валидации (тест не участвует). Качество ранжирования (PR-AUC) растится подбором гиперпараметров CatBoost (ранняя остановка по PRAUC на val) и ансамблем топ-конфигов (Blend). Таблица метрик — при рабочем пороге F1.",
            "Вероятности — относительный риск (case-control 1:1), не реальная распространённость. Precision и PR-AUC относительные; recall от баланса не зависит.",
            "Классы риска на карте — по порогам low/high из metrics.json.",
        ],
        "metrics": metrics,
    }
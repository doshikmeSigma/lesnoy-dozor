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
            {"title": "Точки инициации пожаров", "text": "Реестр 1-ЛО Иркутской области 2016–2025 (02_training). Атрибуты: дата, площадь, лесничество, зона авиаохраны, расстояния до НП/дорог/воды, рельеф."},
            {"title": "Полигоны выгорания", "text": "Аппроксимация кругом равной площади по фактической площади пожара (периметры в реестре отсутствуют)."},
            {"title": "Климат", "text": "ERA5 (Open-Meteo), суточные значения на сетке 0.5°: температура средняя/максимальная, осадки, ветер макс/средний. Куб пополняется ежедневно."},
            {"title": "Рельеф", "text": "SRTM 30 м (AWS elevation tiles): высота, уклон, экспозиция; для карты агрегирован до 300 м и разрезан по районам."},
            {"title": "Векторные слои", "text": "OSM (Overpass): населённые пункты с численностью, дороги по классам, гидрография, аэропорты, ЛЭП, железные дороги; разрезаны по районам."},
            {"title": "Прогноз погоды", "text": "Open-Meteo (без ключа), Яндекс Погода / GIS Метео (по ключу). Растеризация IDW до 100 м/пиксель."},
        ],
        "stats": {"fires": len(fires), "districts": len(districts), "climate": cube_meta},
    }

@router.get("/methods")
def methods_info(u=Depends(sec.current_user)):
    metrics = json.loads((ARTIFACTS / "metrics.json").read_text()) if (ARTIFACTS / "metrics.json").exists() else None
    return {
        "description": [
            "Модели градиентного бустинга (HistGradientBoosting) обучены раздельно на горизонты 24, 48 и 72 часа.",
            "Каждая точка пожара дублируется лагами: база = дата пожара минус горизонт; климатические агрегаты последних суток окна берутся из «прогноза» (в обучении — факт с шумом ошибки прогноза, растущим с горизонтом).",
            "Негативы: случайные точки не ближе 1 км к любому пожару, у НП/дорог/водоёмов и равномерное заполнение; баланс 1:1.",
            "Контроль качества: временное разделение (последний год — тест), ROC-AUC, PR-AUC, F1, Brier.",
            "Логистическая регрессия — базовая модель для сравнения; выбирается в Настройках.",
            "Вероятность 0..1 классифицируется: низкий / средний / высокий риск по порогам из metrics.json.",
        ],
        "metrics": metrics,
    }
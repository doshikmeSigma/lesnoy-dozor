import json
from fastapi import APIRouter, Depends
from core.config import ARTIFACTS, FIRES, CLIMATE, GEO, FEATURES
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
            {"title": "Климат", "text": "NASA POWER (MERRA-2), суточные значения на сетке 0.5°: температура средняя/максимальная, осадки, ветер макс/средний; агрегаты 7/14/21/28/30 суток и климатические аномалии. Куб пополняется ежедневно."},
            {"title": "Рельеф", "text": "SRTM 30 м (AWS elevation tiles): высота, уклон, экспозиция; для карты агрегирован до 300 м и разрезан по районам."},
            {"title": "Векторные слои", "text": "OSM (Overpass): населённые пункты с численностью, дороги по классам, гидрография, аэропорты, ЛЭП, железные дороги, лес; разрезаны по районам."},
            {"title": "Топливо", "text": "ESA WorldCover 2021 v200 (10 м): доли леса/кустарника, трав и болот в радиусах 1, 3 и 5 км."},
            {"title": "История пожаров", "text": "Реестр 1-ЛО и ИСДМ-Рослесхоз: расстояния и counts в радиусах 5/10/20 км, давность; строго до date_base (leak-safe)."},
            {"title": "Прогноз погоды", "text": "Open-Meteo (без ключа) и MET Norway (резерв), Яндекс Погода / GIS Метео (по ключу). Растеризация IDW; ветер в м/с."},
        ],
        "stats": {"fires": len(fires), "districts": len(districts), "climate": cube_meta},
    }

@router.get("/methods")
def methods_info(u=Depends(sec.current_user)):
    metrics = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8")) if (ARTIFACTS / "metrics.json").exists() else None
    return {
        "description": [
            f"Градиентный бустинг CatBoost (CatBoostClassifier) обучен раздельно на горизонты 24, 48 и 72 часа; {len(FEATURES)} признаков.",
            "Признаки: расстояния до НП/дорог/воды/ЛЭП/ж/д/кромки леса, рельеф, природная зона, климатические агрегаты 7/14/21/28/30 суток и аномалии, история пожаров 1-ЛО и ИСДМ в радиусах 5/10/20 км (строго до date_base), доли топлива ESA WorldCover в радиусах 1/3/5 км, календарь (сезонность doy_sin/cos, выходные/праздники, флаг зимы).",
            "Негативы пересэмплируются под каждый горизонт: жёсткие точки в 1.5–15 км от пожара в тот же день плюс случайное заполнение; принудительные зимние негативы у дорог/НП для подавления зимних ложных срабатываний; внутри окна (база, цель] нет пожара в радиусе 1 км; баланс 1:1; типы негативов помечены.",
            "Изотоническая калибровка; протокол A — на val поверх замороженного ансамбля топ-конфигов (Blend). Тестовый год не участвует в отборе. Отбор конфигурации — по PR-AUC spatial CV (блоки 100×100 км, 3 фолдов), сетка из 4 конфигураций.",
            "Рабочий порог максимизирует F1 и выбирается на валидации (тест не участвует). Таблицы метрик разделены на train / validation / test.",
            "Вероятности — относительный риск (case-control 1:1), не реальная распространённость. Precision и PR-AUC относительные; recall от баланса не зависит.",
            "Классы риска на карте — 10 классов с шагом 0.1.",
            "Внешние источники проверены и отклонены по test: CEMS FWI (Δf1 −0.007) и FIRMS VIIRS (cvPR↑, но test Δf1 ≈0 — persistence). ERA5-Land 0.1° — следующий рычаг (загрузка помечена в ROADMAP).",
        ],
        "metrics": metrics,
    }
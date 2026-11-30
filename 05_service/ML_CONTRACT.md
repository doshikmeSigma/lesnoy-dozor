# Контракт ML ↔ сервис (не ломать без согласования)

Бэкенд и микросервисы ожидают строго эти артефакты. Всё внутри `ml/` можно менять свободно,
пока соблюдается контракт ниже.

## 1. Артефакты моделей
- Путь: `05_service/ml/artifacts/model_{H}_{K}.joblib`
  - `H ∈ {24, 48, 72}` — отдельная модель на каждый горизонт (три микросервиса).
  - `K ∈ {gb, lr}` — градиентный бустинг и логистическая регрессия (базовая линия).
- `gb` — `CalibratedClassifierCV(HistGradientBoostingClassifier, method="isotonic")`:
  на sklearn ≥ 1.6 через `FrozenEstimator`, на более старых — `cv="prefit"`.
- `lr` — пайплайн `SimpleImputer(median) → StandardScaler → LogisticRegression`.
- Объект: sklearn-совместимый классификатор с `predict_proba(X)[:, 1]`.
- `X`: float32, shape `(n, 24)`, колонки СТРОГО в порядке `FEATURES` из `core/config.py`:

| # | признак | единицы |
|---|---------|---------|
| 1 | month | 1..12 |
| 2 | zone | 1..4 (природная зона) |
| 3 | dist_settl | км до границы НП |
| 4 | pop_near | чел., ближайший НП |
| 5 | dist_road | м |
| 6 | dist_water | м |
| 7 | dist_forest | м до кромки леса |
| 8 | dist_power | м до ЛЭП |
| 9 | dist_rail | м до ж/д |
| 10 | elev | м |
| 11 | slope | ° |
| 12 | aspect | ° (0..360, -1 = плоско) |
| 13 | dry_days | суток без дождя (<0.5 мм) |
| 14 | p7 | мм за 7 сут |
| 15 | p14 | мм за 14 сут |
| 16 | p21 | мм за 21 сут |
| 17 | p28 | мм за 28 сут |
| 18 | t7 | сумма °C за 7 сут |
| 19 | t14 | сумма °C за 14 сут |
| 20 | t30 | сумма °C за 30 сут |
| 21 | hot_days | суток с Tmax ≥ 30 °C за 30 сут |
| 22 | wind_max | м/с |
| 23 | wind_mean | м/с |
| 24 | wind_min | м/с |

Допустимы NaN: бустинг обрабатывает их сам, в lr-пайплайне есть импутер.

## 2. metrics.json (страница «Методы»)
Схема: `trained_at`, `features`, `thresholds {low, high}`,
`horizons {"24": {n_train, n_val, n_test, split, best_params, gb{...}, lr{...}}, "48": ..., "72": ...}`.
Метрики: roc_auc, pr_auc, accuracy, precision, recall, f1, brier.
Пороги low/high используются для классов риска на карте (низкий/средний/высокий).

## 3. Микросервис прогноза (`forecast_service/app.py`)
- Запуск: `HORIZON=24|48|72 uvicorn forecast_service.app:app --port 8001|8002|8003`.
- `GET /health` → `{horizon, models}`.
- `POST /predict` body `{model: "gb"|"lr", features: [[...24 floats...], ...]}` → `{horizon, model, prob: [...]}`.
- Батч ≤ 200 000 строк.
- Бэкенд ходит в микросервис по `LD_FORECAST_24/48/72`; при недоступности автоматически
  грузит локальный joblib из `ml/artifacts`. После переобучения перезапустить микросервисы
  и backend (локальные модели кэшируются в памяти).

## 4. Датасеты
`ml/artifacts/dataset_{1,2,3}d.parquet`: id, x, y, fire, date_base, date_target, year + FEATURES.
`date_base = date_target − горизонт`. Баланс 1:1.

Негативы свои на каждый горизонт (`s06_dataset.py`): «жёсткие» точки в 1.5–15 км от пожара
в тот же день + случайное заполнение у НП/дорог/водоёмов. Исключение пространственно-временное:
внутри окна `(date_base, date_target]` нет ни одного пожара в радиусе 1 км.

Климатические агрегаты последних суток окна в обучении берутся с шумом ошибки прогноза,
растущим с горизонтом: температура σ = 1.0 + 0.6·h °C, осадки lognormal σ = 0.4 + 0.15·h,
ветер σ = 0.2 + 0.08·h. На боевой прогноз (ветка `forecast`) шум не влияет.

## 5. Сплит и калибровка
train < (max_year − 1), валидация = max_year − 1 (подбор гиперпараметров по PR-AUC + изотоническая
калибровка), тест = max_year. При нехватке данных — random 80/20 с отдельным калибровочным holdout.
Тестовый год не участвует в выборе гиперпараметров.

## 6. Что синхронизировать при изменении признаков
Если меняется состав/порядок признаков — одновременно обновить:
`core/config.py::FEATURES`, `backend/app/services/risk.py::run_risk` (сборка X),
`ml/s06_dataset.py`, `ml/s07_train.py`, `forecast_service/app.py` (размерность), `ML_CONTRACT.md`.
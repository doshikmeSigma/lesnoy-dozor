# Контракт ML ↔ сервис (не ломать без согласования)

Бэкенд и микросервисы ожидают строго эти артефакты. Всё внутри `ml/` можно менять свободно,
пока соблюдается контракт ниже.

## 1. Артефакты моделей
- Путь: `service/ml/artifacts/model_{H}_cat.joblib`, `H ∈ {24, 48, 72}` — отдельная модель на горизонт.
- Объект: `CalibratedClassifierCV` поверх `CatBoostClassifier`
  (depth=4, iterations=600, learning_rate=0.03, loss_function=Logloss,
  bootstrap_type=Bernoulli, subsample=0.8, rsm=0.9, l2_leaf_reg=3.0,
  thread_count=4, random_seed=42, verbose=0, allow_writing_files=False),
  изотоническая калибровка.
  Протокол A (по умолчанию): `FrozenEstimator`/`cv="prefit"`, калибровка на val.
  Протокол B (`--refit-full`): `cv=3` на train+val.
  NaN и константные признаки CatBoost обрабатывает нативно; `DropConstant` не используется.
- API-kind и слот артефакта: `cat`. Логистическая регрессия и HistGB удалены из бою.
- `X`: float32, shape `(n, 35)`, колонки СТРОГО в порядке `FEATURES` из `core/config.py`:

| # | признак | единицы |
|---|---------|---------|
| 1 | month | 1..12 |
| 2 | zone | 1..4 |
| 3 | dist_settl | км до границы НП |
| 4 | pop_near | чел., ближайший НП |
| 5 | dist_road | м |
| 6 | dist_water | м |
| 7 | dist_forest | м до кромки леса (OSM) |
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
| 25 | prev_fire_dist_km | км до ближайшего прошлого пожара 1-ЛО (99 если нет) |
| 26 | fire_n10km_30d | шт пожаров в 10 км за 30 сут до date_base |
| 27 | fire_n10km_365d | шт за 365 сут |
| 28 | days_since_fire_10km | суток с последнего пожара в 10 км (9999 если нет) |
| 29 | isdm_prev_dist_km | км до ближайшей прошлой аномалии ИСДМ (99 если нет) |
| 30 | isdm_dist_7d | км до ближайшей аномалии за 7 сут (99 если нет) |
| 31 | isdm_n10km_7d | шт аномалий в 10 км за 7 сут |
| 32 | isdm_n10km_30d | шт за 30 сут |
| 33 | lc_forest_frac_1km | доля леса/кустарника (WorldCover 10/20) в 1 км |
| 34 | lc_grass_frac_1km | доля трав (WorldCover 30) в 1 км |
| 35 | lc_wetland_frac_1km | доля болот (WorldCover 90) в 1 км |

Допустимы NaN: CatBoost обрабатывает их сам. История считается СТРОГО `< date_base` (leak-safe).
Топливо — ESA WorldCover 2021 v200 (10 м), агрегировано в доли в радиусе 1 км (`s10_landcover.py`).

## 2. metrics.json (страница «Методы»)
Схема: `trained_at`, `features`, `thresholds {low, high}`, `model_kind="cat"`,
`estimator="CatBoostClassifier"`, `protocol`,
`horizons {"24": {n_train, n_val, n_test, split, best_params, cat{...}, decision_threshold, cat_at_thr{...}, op{...}}, ...}`.
Фактическая модель — CatBoost.
`cat`: roc_auc, pr_auc, accuracy, precision, recall, f1, brier (при пороге 0.5).
`op` (recall-first): thr_f1/f2, recall_top5/10/20/30/50, recall_at_prec55, thr_recall80/90/95 + alert_rate.
`decision_threshold = thr_f2`. Пороги low/high — классы риска на карте.
Приоритет — recall при бюджете проверок; precision/PR-AUC относительные (case-control 1:1), recall от баланса не зависит.

## 3. Микросервис прогноза (`forecast_service/app.py`)
- `HORIZON=24|48|72 uvicorn forecast_service.app:app --port 8001|8002|8003`.
- `GET /health` → `{horizon, models}`; `POST /predict` body `{model: "cat", features: [[...35 floats...], ...]}` → `{horizon, model, prob}`.
- `POST /predict_bin?model=cat&n={rows}&p={cols}` — тело `n*p` float32 (little-endian), ответ `prob` float32 (`application/octet-stream`). Батч ≤ 200 000 строк.
- Карта риска (`run_risk`) считается локальным CatBoost в ОДНОМ процессе с нативной многопоточностью (`thread_count` = число ядер, переопределяется `LD_RISK_WORKERS`); микросервисы — опциональный API и резерв, для локального запуска не обязательны (`--no-micro`).
- После переобучения перезапустить backend (модель кэшируется в памяти); микросервисы, если подняты, тоже перезапустить.

## 4. Датасеты
`ml/artifacts/dataset_{1,2,3}d.parquet`: id, x, y, fire, date_base, date_target, year, neg_type + FEATURES.
`date_base = date_target − горизонт`. Баланс 1:1. `neg_type ∈ {pos, hard, rand}`.
Негативы свои на горизонт: жёсткие 1.5–15 км от пожара в тот же день + случайное заполнение
(даты из пожарного пула), запрет пожара в 1 км внутри окна `(date_base, date_target]`.
Климат последних суток окна в обучении — с шумом ошибки прогноза (T σ=1.0+0.6h, осадки lognormal σ=0.4+0.15h,
ветер σ=0.2+0.08h); на боевой прогноз шум не влияет.

## 5. Сплит и калибровка
train < (max_year − 1), val = max_year − 1, test = max_year. Протокол A: изотоническая на val поверх замороженного CatBoost.
Протокол B (`--refit-full`): изотоническая cv=3 на train+val.
Тестовый год не участвует в отборе. Отбор конфигурации — по PR-AUC spatial CV (блоки 100×100 км),
guardrail — recall_top30 не падает; разница <0.005 PR считается шумом.

## 6. Что синхронизировать при изменении признаков
`core/config.py::FEATURES`, `backend/app/services/risk.py::run_risk` (сборка X),
`ml/s06_dataset.py`, `ml/s07_train.py`, `ML_CONTRACT.md`. `forecast_service/app.py` размерностно-агностичен.
Кэш статики риска ключуется числом признаков (`{did}_{res}_{len(FEATURES)}.npz`), кэш истории — датой базы
(`hist/{did}_{res}_{base_date}_{len(FEATURES)}.npz`). Климат на сетке — билинейно (`climate.aggregates_on_grid`),
как `aggregates_at_points` в обучении. Матрица признаков собирается один раз в памяти, сетки признаков
освобождаются перед прогнозом; предсказание — нативными потоками CatBoost.
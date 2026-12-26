> Актуальный сплит: только train (годы < последнего) и test (последний год). Отбор, калибровка и порог — по OOF-прогнозам GroupKFold внутри train. Упоминания val и протоколов A/B ниже устарели.

# Контракт ML ↔ сервис (не ломать без согласования)

Бэкенд и микросервисы ожидают строго эти артефакты. Всё внутри `ml/` можно менять свободно,
пока соблюдается контракт ниже.

## 1. Артефакты моделей
- Путь: `service/ml/artifacts/model_{H}_cat.joblib`, `H ∈ {24, 48, 72}` — отдельная модель на горизонт.
- Объект: `CalibratedClassifierCV` (изотоническая калибровка) поверх:
  - протокол A (по умолчанию): ансамбль `ml.blend.Blend` из топ-K `CatBoostClassifier` (`--topk`, по умолчанию 4), калибровка на val;
  - протокол B (`--refit-full`): один `CatBoostClassifier`, `cv=3` на train+val.
- Базовый `CatBoostClassifier`: `loss_function=Logloss`, `bootstrap_type=Bernoulli`, `subsample=0.8`,
  `rsm=0.9`, `thread_count=4`, `random_seed=42`, `verbose=0`, `allow_writing_files=False`.
  Гиперпараметры подбираются сеткой из 4 конфигураций на val по PR-AUC с ранней остановкой
  `eval_metric="PRAUC"`, `od_type="Iter"`, `od_wait=60`, `use_best_model=True`; отбор по spatial CV
  (GroupKFold-3, блоки 100×100 км, OOF PR-AUC на train+val). NaN и константные признаки CatBoost обрабатывает нативно.
- `Blend` реализует `fit`/`predict`/`predict_proba`/`set_params`, совместим с `FrozenEstimator` и изотонической калибровкой.
- API-kind и слот артефакта: `cat`.
- `X`: float32, shape `(n, 59)`, колонки СТРОГО в порядке `FEATURES` из `core/config.py`:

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
| 25 | t7_anom | аномалия t7 |
| 26 | t30_anom | аномалия t30 |
| 27 | p28_anom | аномалия p28 |
| 28 | dry_days_anom | аномалия dry_days |
| 29 | prev_fire_dist_km | км до ближайшего прошлого пожара 1-ЛО (99 если нет) |
| 30 | fire_n10km_30d | шт пожаров в 10 км за 30 сут до date_base |
| 31 | fire_n10km_365d | шт за 365 сут |
| 32 | days_since_fire_10km | суток с последнего пожара в 10 км (9999 если нет) |
| 33 | isdm_prev_dist_km | км до ближайшей прошлой аномалии ИСДМ (99 если нет) |
| 34 | isdm_dist_7d | км до ближайшей аномалии за 7 сут (99 если нет) |
| 35 | isdm_n10km_7d | шт аномалий в 10 км за 7 сут |
| 36 | isdm_n10km_30d | шт за 30 сут |
| 37 | fire_n5km_30d | шт пожаров в 5 км за 30 сут |
| 38 | fire_n5km_365d | шт в 5 км за 365 сут |
| 39 | fire_n20km_30d | шт в 20 км за 30 сут |
| 40 | fire_n20km_365d | шт в 20 км за 365 сут |
| 41 | isdm_n5km_7d | шт аномалий в 5 км за 7 сут |
| 42 | isdm_n5km_30d | шт в 5 км за 30 сут |
| 43 | isdm_n20km_7d | шт в 20 км за 7 сут |
| 44 | isdm_n20km_30d | шт в 20 км за 30 сут |
| 45 | lc_forest_frac_1km | доля леса/кустарника (WorldCover 10/20) в 1 км |
| 46 | lc_grass_frac_1km | доля трав (WorldCover 30) в 1 км |
| 47 | lc_wetland_frac_1km | доля болот (WorldCover 90) в 1 км |
| 48 | lc_forest_frac_3km | доля леса в 3 км |
| 49 | lc_grass_frac_3km | доля трав в 3 км |
| 50 | lc_wetland_frac_3km | доля болот в 3 км |
| 51 | lc_forest_frac_5km | доля леса в 5 км |
| 52 | lc_grass_frac_5km | доля трав в 5 км |
| 53 | lc_wetland_frac_5km | доля болот в 5 км |
| 54 | doy_sin | sin(2π·(doy-1)/366) |
| 55 | doy_cos | cos(2π·(doy-1)/366) |
| 56 | is_weekend | 0/1 |
| 57 | is_holiday | 0/1 (праздники РФ) |
| 58 | is_pre_holiday | 0/1 (канун праздника) |
| 59 | is_winter | 0/1 (месяцы 11,12,1,2,3) |

Допустимы NaN. История считается СТРОГО `< date_base` (leak-safe). Топливо — ESA WorldCover 2021 v200 (10 м).

## 2. metrics.json (страница «Методы»)
Схема: `trained_at`, `features`, `thresholds {low, high}`, `model_kind="cat"`, `estimator`, `protocol`, `policy`,
`horizons {"24": {n_train, n_val, n_test, split, selection, best_params, best_iteration, val_pr_auc, ensemble[{cfg,seed,val_pr,cv_pr}], cat{...}, decision_threshold, cat_at_thr{...}, train_at_thr{...}, val_at_thr{...}, op{...}}, ...}`, `boxplot`.
`cat`: roc_auc, pr_auc, accuracy, precision, recall, f1, f2, brier (при пороге 0.5).
`cat_at_thr`: те же при рабочем пороге `decision_threshold` — они в таблице «Методы».
`decision_threshold` — bootstrap-медиана F1 на валидации (тест не участвует).
Precision/PR-AUC относительные (case-control); recall от баланса не зависит.

## 3. Микросервис прогноза (`forecast_service/app.py`)
- `HORIZON=24|48|72 uvicorn forecast_service.app:app --port 8001|8002|8003`.
- `GET /health` → `{horizon, models}`; `POST /predict` body `{model:"cat", features:[[...59 floats...],...]}` → `{horizon, model, prob}`.
- `POST /predict_bin?model=cat&n={rows}&p={cols}` — тело `n*p` float32, ответ `prob` float32. Батч ≤ 200 000 строк.
- Карта риска (`run_risk`) считается локальной моделью в одном процессе с нативной многопоточностью CatBoost
  (`LD_RISK_WORKERS`). Микросервисы — опциональный API и резерв (`--no-micro`).
- После переобучения перезапустить backend (модель кэшируется в памяти).

## 4. Датасеты
`ml/artifacts/dataset_{1,2,3}d.parquet`: id, x, y, fire, date_base, date_target, year, neg_type + FEATURES.
`date_base = date_target − горизонт`. `neg_type ∈ {pos, hard, rand, winter}`.
val/test: hard 1.5–15 км от КАЖДОГО пожара в тот же день, баланс 1:1 (честный протокол).
train: hard + дополнительные случайные/зимние негативы (зимние у дорог/НП, только train-годы, `LD_WINTER_FRAC`, по умолчанию 0.5) — подавляют зимние ложные срабатывания, не меняя val/test.
Запрет пожара в 1 км внутри окна `(date_base, date_target]`; never-burned (этот+прошлый год, буфер 500 м); негативы ≥1 км от пожаров и друг от друга.
Климат последних суток окна в обучении — с шумом ошибки прогноза; на боевой прогноз шум не влияет.

## 5. Сплит и отбор
train < (max_year − 1), val = max_year − 1, test = max_year. Протокол A: ансамбль топ-K по spatial CV PR-AUC + изотоническая на val.
Тестовый год не участвует в отборе. Рабочий порог F1 — на val.
`ml/s08_experiments.py` — независимая проверка по spatial CV; на сервис не влияет.

## 6. Что синхронизировать при изменении признаков
`core/config.py::FEATURES`, `backend/app/services/risk.py::run_risk`, `ml/s06_dataset.py`, `ml/s07_train.py`,
`ml/blend.py`, `backend/app/routers/info.py`, `ML_CONTRACT.md`. `forecast_service/app.py` размерностно-агностичен.
Кэш статики/истории ключуется числом признаков (`{did}_{res}_{len(FEATURES)}.npz`, `hist/{did}_{res}_{base_date}_{len(FEATURES)}.npz`).
Климат на сетке — билинейно (`climate.aggregates_on_grid`), как `aggregates_at_points` в обучении.
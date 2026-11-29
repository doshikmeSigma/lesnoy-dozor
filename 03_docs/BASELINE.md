# Как обучался baseline

Baseline решает задачу **возникновения пожара в клетке 1×1 км за сутки**. Дополнительно обучены две модели для хвоста: `large-fire risk` и `triage`. Итоговая версия — **LightGBM v4: ансамбль из 9 моделей** (3 конфигурации × 3 seed).

## 1. Постановка

- Регион: Иркутская область.
- Период: 2021–2025.
- Единица наблюдения: `cell-day`, клетка 1×1 км в проекции Albers, дата.
- Target: `label = 1`, если в клетке в этот день был хотя бы один пожар 1-ЛО; иначе `0`.
- Split:
  - train: 2021–2023, 10 518 строк;
  - validation: 2024, 4 854 строки;
  - test: 2025, 3 846 строк.

Дисбаланс: 1:5 в пользу отрицательных. Это **case-control** выборка, а не реальная распространённость. Поэтому абсолютные вероятности нельзя показывать как «вероятность пожара» без калибровки и поправки на распространённость.

## 2. Данные

| Компонент | Что взято |
|---|---|
| 1-ЛО | 3 214 пожара Иркутской области за 2021–2025; координаты, даты, площадь, лесничество |
| ИСДМ | 9 980 записей 2016–2025; термоаномалии, техногенные, «не обнаружен» |
| Open-Meteo ERA5 archive | 12 точек, ежедневно: T, RH, ветер, осадки, влажность почвы |
| Производные | Нестеров, КПО, VPD, история пожаров, региональная активность, климатология |

Полное описание: [DATASET.md](DATASET.md).

## 3. Признаки

Признаки развивались в четыре шага:

| Версия | Признаков | Что добавлено |
|---|---:|---|
| v1 | 43 | базовые погодные, ISDM и пространственные признаки |
| v2 | 77 | мультирадиусный ISDM, история 5/10/20 км, Нестеров, осадки 14/30 дней |
| v3 | 113 | 36 leak-safe признаков: история клетки и соседей, региональная активность, климатология, сезонность |
| v4 | 140 | 27 признаков: мультирадиусная история 14/30 дней, статические прокси до 2021, календарные гармоники, 14-дневная погода |

### Погода

`temperature_2m_mean`, `relative_humidity_2m_mean`, `wind_ms`, `precipitation_sum`, `soil_moisture_0_to_7cm_mean`, `vpd_kpa`, `precip_3d`, `precip_7d`, `precip_14d`, `precip_30d`, `dry_days_7d`, `dry_days_14d`, `tmax_3d`, `tmax_7d`, `rhmin_3d`, `rhmin_7d`, `windmax_3d`, `windmax_7d`, `days_since_rain`, `soil_anom_7d`, `wind_dir_sin`, `wind_dir_cos`, `elevation`.

### Пожарная опасность и климатология

`nesterov` — накопленный индекс сухости с сбросом после осадков ≥3 мм; `kpo_class` — 1–5 по порогам Нестерова. В v3 добавлены `nesterov_pctl`, `t_anom_clim`, `rh_anom_clim`, `vpd_anom_clim`, `soil_anom_clim`, `cum_precip_anom`, `cum_precip_apr1`, `days_since_heavy_rain`.

### ИСДМ

`isdm_all_1d/3d/7d`, `isdm_cand_7d`, `isdm_5km_1d`, `isdm_5km_3d`, `isdm_10km_1d`, `isdm_10km_3d`, `isdm_20km_3d`, `isdm_20km_7d`, `isdm_cand_10km_7d`, `isdm_tech_10km_7d`, `isdm_nf_10km_7d`, `isdm_10km_14d`, `isdm_dist_7d`, `isdm_prev_dist_km`. В v4 добавлены `isdm_5km_7d`, `isdm_20km_1d`, `isdm_20km_14d`, `isdm_cand_5km_7d`.

Все окна — строго до текущей даты, без утечки.

### История пожаров

`n_fire_7d/14d/30d/365d`, `days_since_fire_10km`, `cell_fire_count_prev`, `les_fire_count_prev`, `les_large_rate_prev`, `fire_5km_1d`, `fire_5km_3d`, `fire_10km_3d`, `fire_20km_3d`, `fire_5km_7d`, `fire_10km_7d`, `fire_20km_7d`, `fire_10km_365d`, `prev_fire_dist_km`, `prev_large_10km_365d`.

В v3 добавлены `cell_fire_1d/3d/7d/30d/1y_prev`, `days_since_cell_fire`, `neighbor_fire_1d/3d/7d`, `fire_prev_dist_1d/3d/14d`, `region_fire_1d/3d/7d/14d`, `region_fire_1d_ratio`, `region_fire_7d_ratio`. В v4 — `fire_10km_1d/14d/30d`, `fire_20km_14d/30d`, `fire_5km_14d`, `days_since_fire_5km`, `days_since_fire_20km`, `fire_prev_dist_30d`.

### Статика и календарь

`cell_lat`, `cell_lon`, `lesnichestvo_near`, `aviation_zone_near`, `forest_purpose_near`, `species_near`, `forest_type_near`, `land_category_near`, `settlement_distance_near`.

В v3 добавлены `cell_hist_fire_count_pre2021`, `cell_hist_large_count_pre2021`, `dist_hist_fire_pre2021`; в v4 — `settlement_dist_mean_10km_pre2021`, `settlement_dist_min_10km_pre2021`, `n_fire_pre2021_10km`, `dist_large_fire_pre2021`, `doy_sin1/cos1/sin2/cos2`, `season_day`, `is_public_holiday`, `is_may_holiday`.

### Защита от утечек

- Все динамические признаки считаются по датам **строго раньше** `D`.
- Статические прокси используют только пожары **до 2021 года**.
- `area_sum`, `is_large`, силы, причина и время ликвидации не входят в признаки.
- 72-часовой target не обучался: текущая case-control выборка исключает ±3 дня вокруг пожара, поэтому `label_72h` совпадает с `label`. Для 72 ч нужна отдельная пересэмплировка негативов.

## 4. Модель

### v4 ensemble

9 моделей LightGBM: 3 конфигурации × 3 seed. Вероятности усредняются.

| Конфигурация | learning_rate | num_leaves | min_data_in_leaf | feature_fraction | bagging_fraction | lambda_l2 |
|---|---:|---:|---:|---:|---:|---:|
| A | 0,03 | 31 | 40 | 0,85 | 0,75 | 0 |
| B | 0,02 | 47 | 40 | 0,65 | 0,75 | 0 |
| C | 0,04 | 63 | 80 | 0,80 | 0,80 | 0 |

Общие параметры:

```python
params = dict(
    objective="binary",
    bagging_freq=1,
    n_estimators=2500,
    early_stopping_rounds=120,
    metric="average_precision",
    seed=42,  # 42, 7, 2024
    verbose=-1,
)
```

Категориальные признаки передаются как `pandas.Categorical`. Early stopping — по validation PR-AUC (2024). Тест 2025 не участвует в выборе гиперпараметров.

### Baseline v2

Для сравнения: одна модель, `learning_rate=0.04`, `num_leaves=63`, `min_data_in_leaf=80`, `feature_fraction=0.8`, `bagging_fraction=0.8`, `n_estimators=1200`, `early_stopping_rounds=80`.

## 5. Метрики

### Основная модель occurrence

| Версия | ROC-AUC | PR-AUC | PR-AUC random | Top-10% поз | Top-30% поз | Top-30% площади |
|---|---:|---:|---:|---:|---:|---:|
| v1, 43 признака | 0,827 | 0,561 | 0,167 | 28,5% | 70,0% | 57,8% |
| v2, 77 признаков | 0,846 | 0,619 | 0,167 | 41,5% | 73,9% | 55,8% |
| v3, 113 признаков | 0,857 | 0,649 | 0,167 | 43,4% | 75,5% | 58,7% |
| **v4 ensemble, 140 признаков** | **0,864** | **0,664** | 0,167 | **44,6%** | **76,9%** | **63,7%** |

v4 на тесте 2025:

| Метрика | Значение |
|---|---:|
| ROC-AUC | 0,8642 |
| PR-AUC | 0,6638 |
| Brier | 0,0908 |
| Top-30% положительных | 76,9% |
| Top-30% площади | 63,7% |
| Top-50% площади | 79,2% |
| Best F1 | 0,609 |

На валидации 2024: ROC-AUC 0,8288, PR-AUC 0,6533, Top-30% площади 54,2%.

### Spatial CV

5-fold `GroupKFold` по блокам 100×100 км на 2021–2024, фиксированные 300 деревьев:

| Метрика | Значение |
|---|---:|
| Mean PR-AUC | 0,5862 |
| Mean ROC-AUC | 0,8011 |
| Разброс PR-AUC по фолдам | 0,544–0,660 |

Это честнее time-split: часть качества держится на знакомых территориях. Для пилота spatial CV — обязательный контроль, а не украшение.

### Калибровка

Isotonic-регрессия обучена на предсказаниях 2024 и применена к 2025:

| Метрика | До | После |
|---|---:|---:|
| ECE | 0,0271 | **0,0142** |
| Brier | 0,0908 | **0,0898** |

Калибровка относится к case-control распространённости 1:5. Для реальной распространённости нужна поправка на prior и данные о числе проверяемых клеток.

### Large-fire risk v4

Target: `is_large = area_sum > 100 га`, обучение на всех строках.

| Метрика | Test 2025 |
|---|---:|
| ROC-AUC | 0,8234 |
| PR-AUC | 0,1887 |
| Базовая частота | 0,0156 |
| Top-30% крупных | 76,7% |
| Top-30% площади | 72,3% |

### Triage v4

Target: `is_large`, обучение только на положительных (обнаруженных очагах).

| Метрика | Test 2025 |
|---|---:|
| ROC-AUC | 0,8469 |
| PR-AUC | 0,3504 |
| Базовая частота | 0,0936 |
| Top-30% крупных | 80,0% |
| Top-30% площади | 72,9% |

## 6. Что дало прирост

| Переход | PR-AUC test | ROC-AUC test | Что изменилось |
|---|---:|---:|---|
| v1 → v2 | 0,561 → 0,619 | 0,827 → 0,846 | мультирадиусный ISDM, история 5/10/20 км, Нестеров, длинные осадки |
| v2 → v3 | 0,619 → 0,649 | 0,846 → 0,857 | история клетки/соседей, региональная активность, климатология |
| v3 → v4 | 0,649 → 0,664 | 0,857 → 0,864 | 14/30-дневная история, статические прокси, гармоники, 14-дневная погода |

Абляция v4 (усреднение по 3 seed):

| Набор | Признаков | Val PR-AUC | Test PR-AUC |
|---|---:|---:|---:|
| v3 | 113 | 0,6509 | 0,6541 |
| + fire multi-radius | 122 | 0,6538 | 0,6612 |
| + strong9 (огонь + статика) | 122 | 0,6542 | 0,6612 |
| + fire + static | 126 | 0,6513 | 0,6626 |
| + fire + static + ISDM + calendar (v4) | 140 | **0,6543** | **0,6623** |

Выбор сделан по validation PR-AUC; тест использован только для отчёта. Разница между наборами в пределах шума, поэтому в v4 оставлен полный набор с запасом на другие регионы.

Точный вклад каждого отдельного признака не измерялся leave-one-out абляцией. Это следующий эксперимент.

## 7. Важность признаков v4

Топ по среднему gain across 9 моделей:

1. `isdm_prev_dist_km`
2. `isdm_dist_7d`
3. `prev_fire_dist_km`
4. `dist_hist_fire_pre2021`
5. `aviation_zone_near`
6. `lesnichestvo_near`
7. `fire_prev_dist_3d`
8. `settlement_distance_near`
9. `days_since_fire_5km`
10. `dist_large_fire_pre2021`
11. `fire_prev_dist_30d`
12. `days_since_fire_20km`
13. `settlement_dist_mean_10km_pre2021`
14. `temperature_2m_mean`
15. `t_anom_clim`

Полный список: `ml_consult/starter/artifacts_v4/importance.csv`.

## 8. Чего в baseline нет

- land cover, DEM и реального слоя населённых пунктов; `settlement_distance_near` — только прокси;
- прогнозной погоды;
- 72-часовой модели (нужна пересэмплировка негативов);
- alert budget;
- массового онлайн-инференса; точечный `/api/predict` уже есть.

## 9. Воспроизведение

```bash
cd ml_consult/starter
python baseline.py           # v1
python baseline_v2.py        # v2
python build_v3_features.py  # starter_v3
python build_v4_features.py  # starter_v4
python baseline_v4.py        # v4 ensemble, spatial CV, calibration, large-fire, triage
```

Артефакты:

- `artifacts_v4/metrics.json`
- `artifacts_v4/gains.csv`
- `artifacts_v4/importance.csv`
- `artifacts_v4/model_A_42.txt` … `model_C_2024.txt`
- `artifacts_v4/feature_columns_v4.json`
- `artifacts_v4/reliability.json`

## 10. Ограничения

- Case-control 1:5: PR-AUC и Brier не равны операционным.
- 2025 — неполный сезон (1-ЛО до 29 сентября).
- Погодные признаки включают день D и наблюдённую погоду ERA5. Это nowcast, а не честный 24-часовой прогноз: в бою на место наблюдений встаёт forecast, и качество будет ниже.
- 1-ЛО — зарегистрированные пожары, есть смещение обнаружения.
- Калибровка относится к выборке, а не к реальной распространённости.
- Spatial CV PR-AUC 0,586 ниже time-split 0,664: модель частично запоминает территории.
- Уровни 1–5 — ранг внутри дня, не официальные классы КПО.

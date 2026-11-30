# Из чего собран датасет

Версия v4: `02_training/data/starter_v4.csv`. 19 218 строк, 166 колонок, из них 140 признаков.

> Примечание: документ описывает датасет v4 из `02_training` — исследовательский baseline для клетки 1×1 км. В основном сервисе `05_service` используется другой датасет: 24 признака, точки вместо клеток, негативы пересэмплируются отдельно под каждый горизонт 24/48/72, изотоническая калибровка. См. `05_service/ML_CONTRACT.md`. Упомянутая ниже как необходимая пересэмплировка негативов под 72 ч в `05_service` уже реализована.

## 1. Источники

| Источник | Что взято | Объём | Роль |
|---|---|---|---|
| **1-ЛО** | пожары: дата, координаты, площадь, лесничество, тип леса, зона | 8 489 пожаров Иркутской области за 2016–2025; 3 214 за 2021–2025 | метки |
| **ИСДМ-Рослесхоз** | реестр 1-ИСДМ: термоаномалии, пожары, техногенные, «не обнаружен» | 9 980 записей за 2016–2025 | признаки и hard negatives |
| **Open-Meteo ERA5 archive** | T, RH, ветер, осадки, влажность почвы | 12 точек × 1 826 дней = 21 912 строк | погода |
| **Производные** | Нестеров, КПО, VPD, история, расстояния, климатология, региональная активность | ~70 признаков | признаки |

### 1-ЛО

Официальный реестр лесных пожаров. Это **зарегистрированные** пожары, а не все возгорания. В Иркутской области за 10 лет 8 489 записей. Для датасета взяты 2021–2025, потому что:

- свежее покрытие и больше признаков;
- 2025 можно использовать как честный тест;
- 2016–2020 остаются для исторических признаков и расширения.

### ИСДМ

Реестр термоаномалий, а не копия 1-ЛО. В нём есть:

- реальные пожары;
- техногенные объекты (буровые, факелы, газовые промыслы);
- «не обнаружен» — проверенные и не подтверждённые аномалии;
- сжигание порубочных остатков;
- пожары на землях иных категорий.

Для признаков используются **все** аномалии с флагами, но для обучения occurrence-модели метки берутся из 1-ЛО. Техногенные и «не обнаружен» не считаются пожарами. Полный разбор: `03_docs/analysis/ISDM_данные_инвентаризация.md`.

### Погода

Open-Meteo archive (ERA5) в 12 точках: широты 52/55/58/61, долготы 100/106/112. Каждая клетка привязана к ближайшей точке. Это грубо для 1×1 км, но лучше, чем один регион.

## 2. Сетка

- Проекция Albers для Иркутской области: `+proj=aea +lat_1=50 +lat_2=60 +lat_0=56 +lon_0=106`.
- Клетка 1×1 км: `cell_x = floor(x / 1000)`, `cell_y = floor(y / 1000)`.
- В данных есть `cell_x`, `cell_y`, `cell_lat`, `cell_lon`.

## 3. Положительные примеры

- Один positive = уникальная пара `(cell_x, cell_y, date)`, где был хотя бы один пожар 1-ЛО.
- Если пожаров несколько, они агрегированы:
  - `n_fires` — число пожаров;
  - `area_sum` — суммарная площадь;
  - `area_max` — максимальная площадь;
  - `is_large` — `area_sum > 100 га`.
- Итого: **3 203 positive cell-day** из 3 214 пожаров (11 пожаров попали в ту же клетку и день).

## 4. Отрицательные примеры

Case-control 1:5.

- На каждый positive — 5 negatives.
- 2 negative в тот же день, 3 — в случайный день того же месяца.
- Клетка выбирается в радиусе 30 км от positive.
- Исключается 5 км вокруг любого пожара и окно ±3 дня.
- Итого: **16 015 negatives**.

Почему так:

- случайные negatives по всей области выучили бы «лес vs не лес»;
- same-day negatives учат пространственный риск;
- random-day negatives добавляют погодную и сезонную вариацию.

## 5. Признаки

### Погода и пожарная опасность

`temperature_2m_mean`, `relative_humidity_2m_mean`, `wind_ms`, `precipitation_sum`, `soil_moisture_0_to_7cm_mean`, `vpd_kpa`, `precip_3d`, `precip_7d`, `precip_14d`, `precip_30d`, `dry_days_7d`, `dry_days_14d`, `tmax_3d`, `tmax_7d`, `rhmin_3d`, `rhmin_7d`, `windmax_3d`, `windmax_7d`, `days_since_rain`, `soil_anom_7d`, `vpd_max_7d`, `weather_dist_km`, `wind_dir_sin`, `wind_dir_cos`, `elevation`, `nesterov`, `kpo_class`.

В v3 добавлены климатологические аномалии: `days_since_heavy_rain`, `t_anom_clim`, `rh_anom_clim`, `vpd_anom_clim`, `soil_anom_clim`, `cum_precip_anom`, `cum_precip_apr1`, `nesterov_pctl`, `nesterov_x_wind`, `vpd_x_wind`, `days_since_rain_x_temp`, `dryness_deficit`. В v4 — `vpd_max_14d`, `rhmin_14d`, `tmax_14d`, `windmax_14d`, `precip_7d_ratio`.

### ИСДМ

`isdm_all_1d`, `isdm_all_3d`, `isdm_all_7d`, `isdm_cand_7d`, `isdm_5km_1d`, `isdm_5km_3d`, `isdm_10km_1d`, `isdm_10km_3d`, `isdm_20km_3d`, `isdm_20km_7d`, `isdm_cand_10km_7d`, `isdm_tech_10km_7d`, `isdm_nf_10km_7d`, `isdm_tech_7d`, `isdm_nf_7d`, `isdm_10km_14d`, `isdm_dist_7d`, `isdm_prev_dist_km`.

В v4 добавлены `isdm_5km_7d`, `isdm_20km_1d`, `isdm_20km_14d`, `isdm_cand_5km_7d`. Все окна — до текущей даты.

### История пожаров

`n_fire_7d`, `n_fire_14d`, `n_fire_30d`, `n_fire_365d`, `days_since_fire_10km`, `cell_fire_count_prev`, `les_fire_count_prev`, `les_large_rate_prev`, `fire_5km_1d`, `fire_5km_3d`, `fire_10km_3d`, `fire_20km_3d`, `fire_5km_7d`, `fire_10km_7d`, `fire_20km_7d`, `fire_10km_365d`, `prev_fire_dist_km`, `prev_large_10km_365d`.

В v3 добавлены `cell_fire_1d`, `cell_fire_3d`, `cell_fire_7d`, `cell_fire_30d`, `cell_fire_1y_prev`, `days_since_cell_fire`, `neighbor_fire_1d`, `neighbor_fire_3d`, `neighbor_fire_7d`, `fire_prev_dist_1d`, `fire_prev_dist_3d`, `fire_prev_dist_14d`, `region_fire_1d`, `region_fire_3d`, `region_fire_7d`, `region_fire_14d`, `region_fire_1d_ratio`, `region_fire_7d_ratio`. В v4 — `fire_10km_1d`, `fire_10km_14d`, `fire_20km_14d`, `fire_5km_14d`, `fire_10km_30d`, `fire_20km_30d`, `days_since_fire_5km`, `days_since_fire_20km`, `fire_prev_dist_30d`.

### Статика и время

`cell_lat`, `cell_lon`, `lesnichestvo_near`, `aviation_zone_near`, `forest_purpose_near`, `species_near`, `forest_type_near`, `land_category_near`, `settlement_distance_near`, `year`, `month`, `doy`, `week`, `is_weekend`.

В v3 добавлены `cell_hist_fire_count_pre2021`, `cell_hist_large_count_pre2021`, `dist_hist_fire_pre2021`, `is_public_holiday`, `is_may_holiday`, `season_day`. В v4 — `settlement_dist_mean_10km_pre2021`, `settlement_dist_min_10km_pre2021`, `n_fire_pre2021_10km`, `dist_large_fire_pre2021`, `doy_sin1`, `doy_cos1`, `doy_sin2`, `doy_cos2`, `cell_fire_count_prev_norm`.

Полный список: `02_training/artifacts_v4/feature_columns_v4.json`.

## 5а. Как строились v3 и v4

v3 и v4 — не новые источники, а более глубокое использование уже собранных данных.

**v3, 36 признаков.** Скрипт `build_v3_features.py`:

- история конкретной клетки за 1/3/7/30 дней и год;
- история 3×3 соседних клеток;
- расстояние до ближайшего пожара за 1/3/14 дней;
- региональная активность за 1/3/7/14 дней и её отношение к норме 2016–2020;
- климатология 2021–2023 по точке погоды: аномалии T, RH, VPD, влажности почвы, накопленных осадков;
- percentile Нестерова;
- статика по пожарам до 2021 года;
- календарь и сезонные взаимодействия.

**v4, 27 признаков.** Скрипт `build_v4_features.py`:

- мультирадиусная история 5/10/20 км за 14/30 дней;
- расстояние до ближайшего крупного пожара до 2021 года;
- прокси освоенности территории по историческим пожарам;
- 14-дневные погодные агрегаты;
- гармоники дня года;
- нормализованная история клетки.

**Защита от утечек.** Все динамические признаки считаются по датам строго раньше `D`. Статические прокси используют только пожары до 2021 года. `label_72h` не входит в признаки: текущая case-control выборка исключает ±3 дня вокруг пожара, поэтому 72-часовой target совпадает с суточным. Для 72 ч нужна отдельная пересэмплировка негативов — в `05_service` она реализована (см. `05_service/ML_CONTRACT.md`).

## 6. Что выкинули

| Что | Почему |
|---|---|
| `area_total`, `area_sum`, `n_fires`, `is_large` как признаки | постфактум, утечка |
| сила и техника | постфактум |
| причина пожара | определяется после |
| время локализации/ликвидации | постфактум |
| `nearest_fire_dist_km` | у positives = 0, мгновенная утечка |
| `fire_wind_ms`, `distance_km`, `det_method` | заполнены только для positives |
| техногенные и «не обнаружен» как пожары | это не пожары |
| 2025 в train | неполный сезон, оставлен только test |
| 2016–2020 в labels | оставлены только для истории; можно расширить |

## 7. Почему 1-ЛО и ИСДМ не объединены в одну метку

По Иркутской области 2024:

| Источник | Записей | Площадь, тыс. га |
|---|---:|---:|
| 1-ЛО | 810 | 245 |
| ИСДМ | 1 453 | 439 |

ИСДМ включает 216 техногенных и 197 «не обнаружен». Наивный матчинг 1-ЛО ↔ ИСДМ по 3 км и ±3 дня дал только 30 совпадений из 810. Это разные выборки, а не «одна лучше другой».

Поэтому:

- 1-ЛО — основные метки;
- ИСДМ — признаки, hard negatives, поиск пропущенных удалённых пожаров.

## 8. Lineage

```text
Реестры 1-ЛО (xls)
  -> fires.pkl / fire_points_irkutsk_2016_2025.csv
  -> positives 2021-2025

ИСДМ 1-ИСДМ (HTML/CSV)
  -> isdm_irkutsk_2016_2025.csv
  -> isdm features

Open-Meteo
  -> weather_irkutsk_daily.csv
  -> weather features + Nesterov/KPO

fire_points + ISDM + weather
  -> raw_grid.pkl (positives + negatives)
  -> starter_irkutsk_2021_2025.csv (v1, 43 features)
  -> starter_v2.csv (v2, 77 features)
  -> starter_v3.csv (v3, 113 features)
  -> starter_v4.csv (v4, 140 features)
  -> artifacts_v4/test_predictions_2025.csv
```

Реестр `fire_points_irkutsk_2016_2025.csv` и погода `weather_irkutsk_daily.csv` также используются основным сервисом `05_service` (скрипты `ml/s04_fires.py`, `ml/s05_climate.py --csv`).

## 9. Качество и ограничения

- 1-ЛО — зарегистрированные пожары; мелкие возгорания могут отсутствовать.
- ДЗЗ видит крупные, наземное патрулирование — мелкие: есть смещение обнаружения.
- Погода привязана к 12 точкам, не к каждой клетке, и включает день D. Это nowcast, а не честный 24-часовой прогноз.
- Нет land cover, DEM, дорог; статические прокси построены по историческим пожарам.
- Case-control 1:5, абсолютные вероятности не калиброваны под реальную распространённость.
- Spatial CV PR-AUC 0,586 ниже time-split 0,664 — часть качества держится на знакомых территориях.
- 2025 — неполный сезон (1-ЛО до 29 сентября).
- Датасет не содержит периметров и суточной динамики.
- 72-часовой target в v4 не обучался: negatives исключают ±3 дня вокруг пожара. В `05_service` обучены отдельные модели 24/48/72 с раздельной пересэмплировкой негативов.

## 10. Как пересобрать

```bash
cd 02_training
python fetch_weather.py
python build_step1.py
python build_step2.py
python build_step3.py
python build_v3_features.py
python build_v4_features.py
python baseline_v4.py
```

Готовые файлы уже лежат в `02_training/data/` и `02_training/artifacts_v4/`.
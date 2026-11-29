# Как работает MVP

«Лесной дозор» — локальный веб-сервис для диспетчера: карта риска на день, очередь очагов и объяснение, почему клетка попала в верх списка.

![Обзор](screenshots/dashboard.jpg)

![Карточка очага](screenshots/detail.jpg)

## 1. Пользовательский сценарий

1. Диспетчер открывает «Обзор».
2. Выбирает дату сезона 2025.
3. Видит карту риска 1×1 км и очередь очагов.
4. Кликает по точке или строке.
5. Получает карточку: вероятность, уровень 1–5, факторы, рекомендация.
6. Переходит в «Бэктест» и смотрит, сколько крупных пожаров и площади ловит модель.
7. В «Методике» читает, какие данные использованы и где ограничения.

```mermaid
flowchart LR
  U[Диспетчер] --> D[Обзор: карта + очередь]
  D --> C[Карточка очага]
  C --> R[Рекомендация]
  D --> B[Бэктест]
  D --> M[Методика]
```

## 2. Архитектура

```mermaid
flowchart LR
  subgraph Browser["Браузер"]
    UI[React + Vite + shadcn/ui]
    MAP[Leaflet + OSM tiles]
  end

  subgraph API["FastAPI :8000"]
    H[/api/health/]
    META[/api/meta/]
    RISK[/api/risk/]
    ALERT[/api/alerts/]
    BT[/api/backtest/]
    DS[/api/dataset/]
  end

  subgraph Data["Артефакты"]
    CELLS[(cells.csv)]
    METRICS[(backtest.json)]
    METAJ[(meta.json)]
    MODEL[(9 LightGBM models)]
  end

  UI --> META
  UI --> RISK
  UI --> ALERT
  UI --> BT
  UI --> DS
  MAP --> UI
  RISK --> CELLS
  ALERT --> CELLS
  BT --> METRICS
  META --> METAJ
  MODEL -. "predict по запросу" .-> API
```

**Почему так.** Для хакатона важнее доказать сценарий и качество, чем поднимать inference-сервер. Прогнозы и признаки для карты предвычислены, API отдаёт их за миллисекунды, UI не зависит от тяжёлых библиотек. Точечный `/api/predict` при этом реально загружает ансамбль и считает вероятность.

## 3. Поток запроса

```mermaid
sequenceDiagram
  participant U as Диспетчер
  participant UI as React
  participant API as FastAPI
  participant D as cells.csv

  U->>UI: выбирает дату
  UI->>API: GET /api/risk?date=2025-07-12
  API->>D: фильтр по дате
  D-->>API: 94 клетки
  API-->>UI: prob, risk_level, lat/lon
  UI->>API: GET /api/alerts?date=...&limit=50
  API-->>UI: топ очагов + explanation
  UI-->>U: карта и очередь
  U->>UI: клик по точке
  UI-->>U: Sheet с вероятностью, факторами и рекомендацией
```

## 4. Оркестрация

В MVP оркестрация — это не «рой агентов», а детерминированный контур: данные → признаки → модель → решение → объяснение → публикация.

```mermaid
flowchart LR
  W[Прогноз погоды] --> F[Feature builder]
  I[ИСДМ] --> F
  L[1-ЛО] --> F
  G[Geo: DEM, land cover, дороги] --> F
  F --> R[Model router]
  R --> M1[Occurrence 24h]
  R --> M2[Occurrence 72h]
  R --> M3[Large-fire risk]
  R --> M4[Triage очага]
  M1 --> D[Decision layer]
  M2 --> D
  M3 --> D
  M4 --> D
  D --> E[Explanation]
  E --> P[API / карта / алерты]
```

В текущем MVP работают только те части, которые нужны для демо:

| Стадия | В MVP | В production |
|---|---|---|
| Данные | CSV + JSON | инкрементальный ingest, PostGIS |
| Признаки | предвычислены | feature store, тайлы |
| Модель | LightGBM v4 ensemble | router + online inference |
| Решение | ранг внутри дня, 5 уровней | калибровка, alert budget, risk-to-values |
| Объяснение | правила по признакам | SHAP + шаблоны/LLM |
| Публикация | FastAPI + React | API + tiles + уведомления |
| Лог | нет | `run_log.json`, метрики, алерты |

## 5. Решение и уровни риска

```mermaid
flowchart TB
  P[Вероятность модели] --> RANK[Ранг внутри дня]
  RANK --> L1[1: низкий]
  RANK --> L2[2: умеренный]
  RANK --> L3[3: повышенный]
  RANK --> L4[4: высокий]
  RANK --> L5[5: критический]
  L1 --> A1[Обычный режим]
  L2 --> A2[Фоновое наблюдение]
  L3 --> A3[Плановый патруль]
  L4 --> A4[Усилить патруль]
  L5 --> A5[Проверить очаг первым]
```

В MVP уровень — это **ранг вероятности внутри дня**. Это честно для демо, но не для боевого режима. В production пороги должны быть калиброваны и привязаны к ёмкости службы: сколько алертов в день она может обработать.

## 6. Экраны

### Обзор

- 5 KPI: PR-AUC, топ-30% площади, spatial CV, число ячеек, модель.
- Карта: точки по клеткам, цвет = уровень.
- Очередь: топ-8 очагов.
- Контекст дня: дата, число пожаров, максимальный риск.

### Очередь очагов

- Полный список топ-50.
- Вероятность, лесничество, факторы, крупность.
- Клик открывает карточку.

### Бэктест

- ROC-AUC, PR-AUC, capture.
- Кумулятивный захват положительных и площади.
- Spatial CV и калибровка ECE.
- Сравнение моделей: v1, v2, v3, v4, large-fire, triage.
- Важность признаков.

### Методика

- Состав датасета.
- Источники и что выкинули.
- Ограничения.
- Ежедневный контур обновления.

## 7. API-контракты

### `GET /api/risk?date=2025-07-12`

```json
{
  "date": "2025-07-12",
  "count": 94,
  "cells": [
    {
      "cell_x": -500,
      "cell_y": -204,
      "lat": 53.935,
      "lon": 98.352,
      "prob": 0.9513,
      "risk_level": 5,
      "label": 1,
      "lesnichestvo": "Нижнеудинское"
    }
  ]
}
```

### `GET /api/alerts?date=...&limit=20`

Добавляет `explanation`, `recommended_action`, `n_fire_7d`, `isdm_cand_10km_7d`, `days_since_rain`, `days_since_fire_5km`, `fire_prev_dist_30d`, `vpd_kpa`, `wind_ms`.

### `GET /api/predict?cell_x=-616&cell_y=-138&date=2025-06-24`

Точечный инференс: backend загружает 9 моделей `model_v4_*.txt`, берёт 140 признаков клетки из `starter_v4.csv` и усредняет вероятности. Это доказывает, что модель не только «лежит в артефактах».

```json
{
  "cell_x": -616,
  "cell_y": -138,
  "date": "2025-06-24",
  "prob_model": 0.9476,
  "prob_stored": 0.9476,
  "model": "v4 ensemble (9 models)",
  "features": 140,
  "label": 1
}
```

### `GET /api/backtest`

```json
{
  "test": {"roc_auc": 0.864, "pr_auc": 0.664, "capture_area_top30": 0.637},
  "gains": [{"label": "10%", "pos": 44.6, "area": 42.5}],
  "models": [{"name": "v4 ensemble", "roc": 0.864, "pr": 0.664}],
  "calibration": {"ece_raw": 0.027, "ece_isotonic": 0.014},
  "spatial_cv": {"mean_pr_auc": 0.586, "mean_roc_auc": 0.801}
}
```

## 8. Данные в MVP

`backend/data/cells.csv` — это срез теста 2025:

- 3 846 строк;
- 163 даты;
- 23,6 клетки на дату в среднем, до 94;
- 140 признаков в модели;
- поля: координаты, вероятность, уровень, факт, площадь, признаки, объяснение.

`cells.csv` собран из `starter_v4.csv` и `artifacts_v4/test_predictions_2025.csv`. Скрипт: `backend/scripts/prepare_data.py`.

## 9. Почему такой дизайн

| Решение | Почему |
|---|---|
| Предвычисленные прогнозы | Демо не зависит от тяжёлого inference, быстрее и надёжнее |
| FastAPI | Простой API, swagger, легко добавить online inference |
| Vite + React | Быстрый локальный запуск, shadcn-компоненты |
| Leaflet + OSM | Бесплатная карта, не требует ключей |
| Ранг внутри дня | Уровни 1–5 остаются понятными; калибровка вероятностей — отдельный слой |
| shadcn/ui | Светлый минимализм, чёрный текст, управляемые компоненты |
| Без LLM в ядре | Прогноз детерминирован; объяснения шаблонные |

## 10. Проверка

- `pytest` — 7 тестов API.
- `npm run build` — production-сборка.
- Скриншоты: `docs/screenshots/dashboard.jpg`, `backtest.jpg`, `detail.jpg`, `methodology.jpg`.
- Backend отдаёт `frontend/dist` на `:8000`; проверено `curl` и браузером.

## 11. Что дальше

1. Массовый online inference вместо предвычисленных прогнозов.
2. Alert budget и precision@K.
3. Land cover, DEM, дороги и прогнозная погода.
4. 72-часовой target с отдельной пересэмплировкой негативов.
5. Оркестратор в `run_log.json` и ежедневный cron.
5. Добавить второй экран «триаж очагов» с ожидаемой площадью.

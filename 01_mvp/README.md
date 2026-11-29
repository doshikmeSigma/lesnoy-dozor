# MVP «Лесной дозор»

Локальный веб-сервис для диспетчера: карта риска лесных пожаров 1×1 км, очередь очагов, объяснение факторов и бэктест.

- **Backend:** FastAPI, pandas, LightGBM v4 ensemble (9 моделей), 140 признаков.
- **Frontend:** Vite + React + TypeScript + Tailwind + shadcn/ui.
- **Карта:** Leaflet + OSM, светлая подложка, цвет точки = уровень риска 1–5.
- **Данные:** 3 846 cell-day на 163 даты сезона 2025, Иркутская область.

## Запуск

Нужен Python 3.11+.

```bash
cd 01_mvp/backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

Откройте http://127.0.0.1:8000. Backend отдаёт собранный frontend из `frontend/dist`, поэтому `npm install` для просмотра не обязателен.

Swagger: http://127.0.0.1:8000/docs

## Frontend для разработки

```bash
cd 01_mvp/frontend
npm install
npm run dev
```

Vite откроется на http://localhost:5173 и проксирует `/api` на `127.0.0.1:8000`.

Сборка:

```bash
npm run build
```

## API

| Метод | Путь | Что возвращает |
|---|---|---|
| GET | `/api/health` | статус, число строк и дат |
| GET | `/api/meta` | регион, период, default_date, dataset |
| GET | `/api/dates` | даты, число строк, пожаров, max_prob |
| GET | `/api/risk?date=YYYY-MM-DD` | все клетки дня с prob и risk_level |
| GET | `/api/alerts?date=...&limit=20` | топ очагов с объяснением и рекомендацией |
| GET | `/api/predict?cell_x=-616&cell_y=-138&date=2025-06-24` | точечный инференс 9 моделей |
| GET | `/api/backtest` | метрики, gains, spatial CV, калибровка, importance |
| GET | `/api/dataset` | состав датасета и ограничения |

Пример:

```bash
curl "http://127.0.0.1:8000/api/predict?cell_x=-616&cell_y=-138&date=2025-06-24"
```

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

## Структура

```text
01_mvp/
  backend/
    app/main.py              FastAPI, загрузка моделей и данных
    data/cells.csv           прогнозы + признаки + объяснения
    data/backtest.json       метрики, spatial CV, калибровка
    models/model_v4_*.txt    9 моделей LightGBM v4
    models/feature_columns_v4.json
    scripts/prepare_data.py  сборка cells.csv из 02_training
    tests/test_api.py        7 тестов API
  frontend/
    src/App.tsx              оболочка, загрузка данных, вкладки
    src/pages/               Обзор, Очередь, Бэктест, Методика
    src/components/          карта, карточка, очередь, shadcn/ui
    dist/                    готовая production-сборка
```

## Проверка

```bash
cd 01_mvp/backend
python3 -m pytest -q
```

Ожидается `7 passed`.

## Что важно знать

- Прогнозы для карты предвычислены на 2025; `/api/predict` считает вероятность по запросу.
- Вероятности — case-control 1:5: это относительный риск, а не калиброванная абсолютная вероятность.
- Уровни 1–5 — ранг внутри дня, не официальные классы КПО.
- Погода наблюдённая и включает день D: это nowcast, а не честный 24-часовой прогноз.
- 72-часовой модели пока нет: нужна отдельная пересэмплировка негативов.

## Документация

- [Как работает MVP](../03_docs/MVP.md)
- [Как обучался baseline](../03_docs/BASELINE.md)
- [Из чего собран датасет](../03_docs/DATASET.md)
- [Как реализовать полную идею](../03_docs/IMPLEMENTATION.md)
- [Как улучшать модель](../03_docs/IMPROVEMENTS.md)
- [Проверка MVP](../03_docs/VERIFICATION.md)

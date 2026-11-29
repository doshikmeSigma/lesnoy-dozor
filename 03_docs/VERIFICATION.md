# Проверка MVP

## Backend

```bash
cd mvp/backend
python3 -m pytest -q
```

Результат: `7 passed`.

Проверенные endpoints:

| Endpoint | Статус |
|---|---|
| `/api/health` | 200, `{"ok": true, "rows": 3846, "dates": 163}` |
| `/api/meta` | 200 |
| `/api/dates` | 200, 163 даты |
| `/api/risk?date=2025-07-12` | 200, 94 клетки |
| `/api/alerts?date=2025-07-12&limit=20` | 200, отсортировано по `prob` |
| `/api/predict?cell_x=-616&cell_y=-138&date=2025-06-24` | 200, `prob_model` совпадает с сохранённой, 9 моделей, 140 признаков |
| `/api/backtest` | 200, метрики, gains, spatial CV, калибровка |
| `/api/dataset` | 200 |

## Frontend

```bash
cd mvp/frontend
npm run build
```

Результат: production-сборка успешна, `dist/` создан.

`npm run lint` — только warning'и Fast Refresh и set-state-in-effect, ошибок нет.

## Визуальная проверка

Скриншоты сняты в BB browser с локального `http://127.0.0.1:8000`:

- `docs/screenshots/dashboard.jpg` — обзор, карта, очередь.
- `docs/screenshots/backtest.jpg` — график и таблица моделей.
- `docs/screenshots/detail.jpg` — карточка очага.
- `docs/screenshots/methodology.jpg` — методика и ограничения.

## Проверенные метрики

| Метрика | Значение |
|---|---:|
| Test ROC-AUC | 0,864 |
| Test PR-AUC | 0,664 |
| Top-30% площади | 63,7% |
| Spatial CV PR-AUC | 0,586 |
| ECE после isotonic | 0,014 |
| `/api/predict` vs CSV | 0,9476 vs 0,9476 |

## Известные ограничения проверки

- Прогнозы для карты предвычислены на 2025; точечный online inference проверен, массовый — нет.
- Карта использует OSM tiles; без интернета подложка не загрузится, точки останутся.
- Абсолютные вероятности не калиброваны под реальную распространённость; ECE относится к case-control 1:5.
- 2025 — неполный сезон.
- Spatial CV ниже time-split: это ожидаемо и отражено в UI.

# Лесной дозор — хакатон Авиалесоохраны

Архив проекта: рабочий MVP, обучение модели, документация и материалы кейса.

## Структура

```text
lesnoy_dozor_hackathon/
├── 01_mvp/          FastAPI + React/shadcn MVP, модели и предвычисленные прогнозы
├── 02_training/     датасеты, скрипты обучения, модели, метрики, эксперименты
├── 03_docs/         шесть документов проекта, скриншоты и разборы
├── 04_materials/    PDF кейса и презентация команды
└── README.md
```

| Папка | Что внутри |
|---|---|
| `01_mvp` | backend FastAPI, frontend Vite/React/shadcn, 9 моделей LightGBM v4, данные для карты, тесты |
| `02_training` | `starter_v4.csv`, скрипты сборки признаков, `baseline_v4.py`, артефакты v2/v4, оркестратор |
| `03_docs` | `MVP.md`, `BASELINE.md`, `DATASET.md`, `IMPLEMENTATION.md`, `IMPROVEMENTS.md`, `VERIFICATION.md` |
| `04_materials` | исходный кейс и презентация команды |

## Быстрый запуск MVP

Нужен Python 3.11+.

```bash
cd 01_mvp/backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

Откройте http://127.0.0.1:8000 — backend отдаёт уже собранный frontend из `01_mvp/frontend/dist`.

Для разработки frontend:

```bash
cd 01_mvp/frontend
npm install
npm run dev
```

Vite откроется на http://localhost:5173 и проксирует `/api` на `127.0.0.1:8000`.

## Что показывает MVP

- карта риска 1×1 км на выбранную дату сезона 2025;
- 5 уровней риска (ранг внутри дня);
- очередь очагов с объяснением и рекомендацией;
- бэктест: ROC-AUC, PR-AUC, capture, spatial CV, калибровка;
- карточка очага: вероятность, факторы, погода, история;
- точечный `/api/predict`, который реально загружает 9 моделей и считает вероятность.

## Модель

Итоговая версия — **LightGBM v4 ensemble**: 3 конфигурации × 3 seed, 140 признаков.

| Метрика, тест 2025 | v2 | v4 ensemble |
|---|---:|---:|
| ROC-AUC | 0,846 | **0,864** |
| PR-AUC | 0,619 | **0,664** |
| Топ-30% площади | 55,8% | **63,7%** |
| Топ-30% положительных | 73,9% | **76,9%** |
| Brier | 0,0955 | **0,0908** |

- Spatial CV по блокам 100×100 км: PR-AUC **0,586**, ROC-AUC **0,801**.
- Калибровка isotonic: ECE **0,027 → 0,014**.
- Large-fire v4: PR-AUC 0,189, top-30% площади 72%.
- Triage v4: PR-AUC 0,350, top-30% крупных 80%.

Подробности: `03_docs/BASELINE.md`.

## Документация

- [Как работает MVP](03_docs/MVP.md) — сценарий, архитектура, Mermaid-схемы, API.
- [Как обучался baseline](03_docs/BASELINE.md) — данные, признаки, гиперпараметры, метрики, spatial CV, калибровка.
- [Из чего собран датасет](03_docs/DATASET.md) — источники, positive/negative sampling, что выкинули, lineage.
- [Как реализовать их идею полностью](03_docs/IMPLEMENTATION.md) — продукт, data platform, router моделей, decision layer, деплой.
- [Как улучшать модель и продукт](03_docs/IMPROVEMENTS.md) — что сделано, что дальше, 30/60/90.
- [Проверка MVP](03_docs/VERIFICATION.md) — тесты, API, скриншоты.
- [Разбор презентации и идеи](03_docs/analysis/разбор_презентации_и_идеи.md)
- [Инвентаризация ИСДМ](03_docs/analysis/ISDM_данные_инвентаризация.md)
- [Оркестрация и улучшение модели](03_docs/analysis/оркестрация_и_улучшение_модели.md)

## Обучение

Все данные и артефакты уже лежат в `02_training`:

```bash
cd 02_training
pip install -r requirements.txt

# финальная модель v4: ансамбль, spatial CV, калибровка, large-fire, triage
python baseline_v4.py
```

Пересборка датасета:

```bash
python build_step1.py
python build_step2.py
python build_step3.py
python build_v3_features.py
python build_v4_features.py
python baseline_v4.py
```

Основные файлы:

- `02_training/data/starter_v4.csv` — 19 218 строк, 140 признаков;
- `02_training/artifacts_v4/model_*.txt` — 9 моделей;
- `02_training/artifacts_v4/metrics.json` — метрики, spatial CV, калибровка;
- `02_training/artifacts_v4/importance.csv` — важность признаков.

## Что важно знать

- Прогнозы для карты **предвычислены** на 2025 год; `/api/predict` считает точечно.
- Вероятности — **case-control 1:5**, это относительный риск, а не реальная распространённость.
- Погода наблюдённая ERA5 и включает день D: это **nowcast**, а не честный 24-часовой прогноз. Для боевого режима нужен forecast ECMWF/GFS.
- Spatial CV PR-AUC 0,586 ниже time-split 0,664: модель частично запоминает территории.
- 72-часовой target пока не обучен: negatives исключают ±3 дня вокруг пожара, нужна отдельная пересэмплировка.
- Нет land cover, DEM и дорог — только прокси по историческим пожарам.

## Что не включено в архив

- `node_modules` — устанавливается через `npm install`.
- Исходные реестры 1-ЛО (папка `Хакатон_1...`, ~214 МБ) — не включены из-за размера. Обработанные данные и все признаки лежат в `02_training/data`.
- Исходная рабочая папка проекта с промежуточными файлами — не включена; здесь только собранные результаты.

## Проверки

- `pytest` — 7 тестов API, все проходят.
- `npm run build` — production-сборка успешна.
- Все основные эндпоинты отвечают 200.
- Скриншоты: `03_docs/screenshots/`.

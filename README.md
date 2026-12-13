# Лабораторная работа №3. Модульный конвейер данных и версионирование артефактов (DVC)

Задача: обнаружение аномально долгих поездок такси (`trip_duration > 3600 с`).
Код из ноутбуков lab1 (модель) и lab2 (контракт данных) вынесен в скрипты `src/`,
а тяжёлые файлы (данные, признаки, модели) версионируются через DVC и не попадают в Git.

## Структура

```
taxi_pipeline/
├── dvc.yaml            # описание стадий конвейера (граф зависимостей)
├── params.yaml         # все параметры: границы контракта, split, гиперпараметры, порог
├── requirements.txt
├── setup_dvc.sh        # git init + dvc init + remote + dvc add + dvc push
├── src/
│   ├── utils.py            # загрузка params.yaml, пути
│   ├── data_validation.py  # контракт Great Expectations + quality gate   (lab2, п. 3-6)
│   ├── clean.py            # стадия prepare: валидация -> очистка -> gate (lab2, п. 5-10)
│   ├── features.py         # стадия featurize: признаки + временной split (lab1, п. 8-9)
│   ├── train.py            # стадия train: модель, порог, финальная модель (lab1, п. 10-11, 13)
│   ├── evaluate.py         # стадия evaluate: метрики holdout, графики + run в MLflow (lab1, п. 12; лаба 4)
│   ├── predict.py          # стадия predict: предсказания на test.csv
│   ├── baseline.py         # стадия baseline: Dummy / LogReg / Ridge + MLflow    (лаба 4)
│   └── tracking.py         # общие функции MLflow: URI, git-тег, логирование модели (лаба 4)
├── data/raw/           # train.csv, test.csv — под контролем DVC
├── models/ metrics/ reports/
```

## Что куда делегировано

| Ноутбук | Что было | Где теперь |
|---|---|---|
| lab2 п. 3-6 | `EXPECTATIONS`, `validate_dataframe`, `quality_gate` | `src/data_validation.py` |
| lab2 п. 7-10 | `clean_taxi_data`, профили, сохранение | `src/clean.py` |
| lab1 п. 8-9 | `make_features`, split 70/15/15 по времени | `src/features.py` |
| lab1 п. 10-11, 13 | HistGradientBoosting, порог по recall 90%, финальная модель | `src/train.py` |
| lab1 п. 12 + итоговые ячейки | holdout-метрики, таблица ошибок | `src/evaluate.py` |
| lab1 п. 13 | предсказания на test | `src/predict.py` |

Что изменилось по сравнению с ноутбуками:

- константы (`3600`, границы NYC, доли split, гиперпараметры, `TARGET_RECALL`) вынесены в `params.yaml`;
- нет `google.colab`, `display`, `!pip` — скрипты работают из консоли и в CI;
- каждая стадия — отдельный CLI-модуль (`python -m src.<stage>`), читает вход с диска и пишет выход на диск;
- quality gate по-настоящему останавливает конвейер: при нарушении контракта `quality_gate` бросает `ValueError`, стадия `prepare` падает, следующие стадии не запускаются;
- EDA (графики распределений, VIF, корреляции из lab1 п. 3-6) в конвейер не включён: это разведка, а не воспроизводимый шаг.

## Быстрый старт

```bash
pip install -r requirements.txt
# положить train.csv и test.csv в data/raw/
bash setup_dvc.sh ../dvc_storage     # путь к локальному remote
```

Вручную то же самое:

```bash
git init && dvc init
dvc remote add -d storage ../dvc_storage
dvc add data/raw/train.csv data/raw/test.csv   # создаст *.dvc и .gitignore для CSV
git add data/raw/*.dvc data/raw/.gitignore .dvc
dvc repro                                      # запуск всех стадий
git add dvc.yaml dvc.lock params.yaml src
git commit -m "pipeline"
dvc push                                       # данные и артефакты -> remote
```

## Демонстрация версионирования

```bash
# 1. изменить параметр, например threshold.target_recall: 0.90 -> 0.95
dvc repro            # пересчитаются только train, evaluate, predict (prepare и featurize из кэша)
dvc metrics diff     # сравнение метрик с предыдущим коммитом
git commit -am "target_recall 0.95" && dvc push

# 2. вернуться к прошлой версии
git checkout HEAD~1
dvc checkout         # файлы данных и моделей возвращаются к состоянию того коммита

# 3. на чистой машине
git clone <repo> && cd <repo>
dvc pull             # скачает данные и артефакты из remote
dvc repro            # ничего не пересчитывает, если всё актуально
```

Полезно для отчёта: `dvc dag` (граф стадий), `dvc status`, `dvc params diff`, `git log -- data/raw/train.csv.dvc`.

## Что лежит в Git, а что в DVC

| В Git | В DVC (remote) |
|---|---|
| `src/`, `params.yaml`, `dvc.yaml`, `dvc.lock` | `data/raw/*.csv` |
| `data/raw/*.csv.dvc` (хэш и размер файла) | `data/processed/`, `data/features/` |
| `.dvc/config`, `.dvcignore`, `.gitignore` | `models/*.joblib`, `data/predictions/` |
| `models/threshold.json`, `metrics/metrics.json` (маленькие, читаются как метрики) | |


---

# Лабораторная работа №4. Baseline-модель и трекинг экспериментов (MLflow)

Цель: обучить первую итерацию модели и автоматически логировать гиперпараметры, метрики
(ROC-AUC, F1, RMSE) и веса моделей в MLflow.

## Что обучается

Все модели обучаются на одних и тех же признаках и временном split из стадии `featurize`.
Метрики считаются на holdout (последние 15% по времени).

| Run в MLflow | Задача | Модель | Стадия |
|---|---|---|---|
| `dummy_classifier` | аномалия (> 3600 с) | `DummyClassifier(prior)`: нижняя граница качества | `baseline` |
| `logreg_classifier` | аномалия | `Imputer → StandardScaler → LogisticRegression(class_weight=balanced)` | `baseline` |
| `dummy_regressor` | `log1p(trip_duration)` | `DummyRegressor(mean)` | `baseline` |
| `ridge_regressor` | `log1p(trip_duration)` | `Imputer → StandardScaler → Ridge` | `baseline` |
| `hgb_classifier` | аномалия | основная модель `HistGradientBoostingClassifier` из стадии `train` | `evaluate` |

Порог классификации для F1 подбирается на calibration (максимум F1) и затем применяется к holdout.
На holdout порог не подбирается. Для `hgb_classifier` отдельно логируются метрики рабочего порога
(recall ≥ 90%) с суффиксом `_at_target_recall`.

## Что логируется в каждый run

- **параметры:** гиперпараметры модели из `params.yaml` (`baseline.*`, `model.*`), `seed`, число признаков,
  выбранный порог, границы обрезки прогноза;
- **метрики:** для train / cal / holdout. Классификация: `roc_auc`, `pr_auc`, `f1`, `precision`, `recall`.
  Регрессия: `rmse_log`, `rmse_sec`, `rmse_sec_normal` (только поездки ≤ 1 ч), `mae_sec`, `r2_log`;
- **артефакты:** веса модели (`mlflow.sklearn`, `model/`), ROC/PR-кривые или scatter «прогноз–факт»,
  `params.yaml`, список признаков (`features.json`), для HGB ещё `threshold.json`;
- **теги:** `git_commit` (с суффиксом `-dirty`, если код не закоммичен), `stage`, `task`, `model_family`,
  размеры выборок.

## Запуск

```bash
pip install -r requirements.txt
dvc repro                       # стадии evaluate и baseline пишут runs в MLflow
python scripts/mlflow_ui.py     # MLflow UI: http://127.0.0.1:5000
```

`scripts/mlflow_ui.py` запускает `mlflow ui --backend-store-uri sqlite:///mlflow.db` с исправлением
MIME-типов. На Windows Python берёт их из реестра, и если там `.js → text/plain`, UI отдаёт свой JS
как текст, а браузер показывает белый экран. Исправление (`scripts/_mime_fix/sitecustomize.py`)
действует только на процессы, запущенные этим скриптом, реестр не меняется.

Хранилище MLflow задаётся в `params.yaml → mlflow.tracking_uri` (по умолчанию локальная `mlflow.db`).
Переменная окружения `MLFLOW_TRACKING_URI` его перекрывает, например для удалённого сервера.
`mlflow.db` и `mlruns/` не версионируются ни в Git, ни в DVC (см. `.gitignore`).

Загрузка весов из MLflow:

```python
import mlflow
model = mlflow.sklearn.load_model("runs:/<run_id>/model")
```

## Результаты (holdout, 218 687 поездок, доля аномалий 1.15%)

| Модель | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|
| dummy_classifier | 0.500 | 0.011 | 0.023 |
| logreg_classifier | 0.922 | 0.272 | 0.368 |
| **hgb_classifier** | **0.936** | **0.528** | **0.540** |

| Модель | RMSE (log) | R² (log) | RMSE, с | RMSE ≤ 1 ч, с | MAE, с |
|---|---|---|---|---|---|
| dummy_regressor | 0.814 | -0.006 | 3277 | 655 | 601 |
| ridge_regressor | **0.614** | **0.427** | 3341 | 906 | **528** |

Выводы:

- Обе baseline-модели заметно лучше Dummy по ранжирующим метрикам. Основная модель HGB даёт
  почти вдвое больший PR-AUC, чем LogReg (0.53 против 0.27): нелинейность действительно нужна.
- Ridge выигрывает у Dummy по RMSE в log-шкале (на этой шкале модель и обучалась) и по MAE,
  но проигрывает по RMSE в секундах. Модель линейна по `log1p(duration)`, поэтому прогноз растёт
  экспоненциально с `distance_km`. На поездках длиннее 40 км (аэропорты) она даёт 30 000–86 000 с
  вместо ~2 000–3 500 с, и 1% таких ошибок даёт ~70% квадратичной ошибки. Прогнозы обрезаются
  границами контракта данных `[duration_min_sec, duration_max_sec]`. Без обрезки RMSE был 3913 с.
  Следующая итерация: `log(distance)` как признак или нелинейный регрессор.
- RMSE в секундах (~3300) в основном определяют поездки длиной ~86 000 с (ошибки таксометра).
  Поэтому дополнительно логируется `rmse_sec_normal` по поездкам ≤ 1 ч.

## Сравнение экспериментов

В MLflow UI: эксперимент `taxi-anomaly-baseline` → отметить runs → **Compare**
(параллельные координаты, scatter по метрикам). Из кода:

```python
mlflow.search_runs(experiment_names=["taxi-anomaly-baseline"],
                   order_by=["metrics.holdout_pr_auc DESC"])
```

Новый эксперимент (например, `baseline.logreg.C: 0.1` в `params.yaml`) запускается через
`dvc repro` и попадает в MLflow как новый run. Метрики можно сравнить и средствами DVC:
`dvc metrics diff`.

---

# Лабораторная работа №5. Контроль качества и непрерывная интеграция (CI)

Цель: при каждом коммите автоматически запускать линтер кода, тесты данных (контракт из ЛР2)
и юнит-тесты функций предобработки.

## Что проверяется

| Проверка | Инструмент | Что делает |
|---|---|---|
| Линтер | `ruff` (правила E, W, F, I, B, UP; настройки в `pyproject.toml`) | стиль, неиспользуемые импорты и переменные, порядок импортов, типичные ошибки |
| Конфигурация конвейера | `dvc dag`, `tests/test_config.py` | `dvc.yaml` собирается в граф; стадии ссылаются на существующий код и параметры |
| Тесты данных | `tests/test_data_contract.py` + Great Expectations | контракт из ЛР2 проходит на реальных данных; каждое нарушение (дубль id, чужой vendor, пассажиры вне 1–6, координаты вне NYC, пропуски, лишняя колонка) ловится своим правилом; quality gate блокирует плохую выборку |
| Юнит-тесты | `pytest`: `test_clean.py`, `test_features.py`, `test_models.py` | очистка (границы включительно, дубли, неизменность входа, идемпотентность), признаки (нет утечки, час пик/выходные, расстояние, направление), целевая переменная, временной split, подбор порога, метрики |

Тестовые данные: `tests/fixtures/train_sample.csv` — 400 реальных строк из `train.csv`.
Полный датасет хранится в DVC и раннеру CI недоступен, поэтому тест на нём помечен маркером `data`
и запускается только локально (`pytest -m data`, ~1,5 мин на 1,46 млн строк).

## Где запускается

1. **GitHub Actions** (`.github/workflows/ci.yml`) — на каждый `push` в любую ветку, на pull request и
   вручную. Три параллельных задания: `lint`, `data-tests`, `unit-tests`. Отчёты JUnit и покрытие
   сохраняются как артефакты запуска. Зависимости зафиксированы в `requirements.txt` /
   `requirements-dev.txt`, pip-кэш ускоряет повторные запуски.
2. **pre-commit** (`.pre-commit-config.yaml`) — локально перед каждым `git commit`: ruff и быстрые
   юнит-тесты (~10 с). Коммит не создаётся, если проверка не прошла. Хуки берут инструменты из
   активного `.venv`.

## Запуск локально

```bash
pip install -r requirements-dev.txt
pre-commit install                     # включить проверки перед коммитом
ruff check .                           # линтер
pytest -m "not data"                   # все тесты, как в CI
pytest -m data                         # контракт на полном датасете (нужен dvc pull)
pytest --cov=src --cov-report=term     # с покрытием
```

---

# Лабораторная работа №6. REST API для инференса и контейнеризация

Сервис на FastAPI предсказывает, будет ли поездка аномально долгой (> 1 ч), по данным, известным в момент
посадки. Код — пакет `app/`; признаки строятся той же функцией `make_features`, что и при обучении.

| Метод | Путь | Что делает |
|---|---|---|
| GET | `/health` | статус сервиса и загружена ли модель (503, если нет) |
| GET | `/model/info` | тип модели, хэш файла, признаки, порог, target recall |
| POST | `/predict` | одна поездка → `is_anomaly`, `anomaly_probability`, `threshold` |
| POST | `/predict/batch` | до 1000 поездок за запрос |
| GET | `/docs` | интерактивная документация Swagger UI |

Валидация (Pydantic, `app/schemas.py`): типы полей, `vendor_id ∈ {1, 2}`, `store_and_fwd_flag ∈ {N, Y}`,
пассажиры и координаты в границах из `params.yaml → validation` (тот же контракт, что в ЛР2), время без
часового пояса. Лишние поля запрещены — в том числе `trip_duration` и `dropoff_datetime`, которых нет в момент
посадки (защита от утечки целевой переменной). Ошибка → HTTP 422 с указанием поля.

## Запуск

```bash
dvc pull                                      # модель models/final_model.joblib (или dvc repro)
uvicorn app.main:app --reload                 # локально: http://127.0.0.1:8000/docs

docker build -t taxi-anomaly-api:0.6.0 .      # образ ~470 МБ: python:3.12-slim + только зависимости инференса
docker run --rm -p 8000:8000 taxi-anomaly-api:0.6.0
docker compose up --build                     # то же через docker-compose.yml
```

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"vendor_id": 2,
  "pickup_datetime": "2016-06-10T17:30:00", "passenger_count": 2, "pickup_longitude": -73.985,
  "pickup_latitude": 40.758, "dropoff_longitude": -73.7781, "dropoff_latitude": 40.6413}'
# {"id":null,"is_anomaly":true,"anomaly_probability":0.98995...,"threshold":0.30602...}
```

Образ: зависимости ставятся отдельным слоем из `requirements-api.txt` (без Great Expectations, MLflow, DVC;
версии scikit-learn/numpy/pandas совпадают с обучением), в контекст сборки по белому списку `.dockerignore`
попадают только код инференса, `params.yaml` и модель; процесс работает от непривилегированного пользователя;
`HEALTHCHECK` опрашивает `/health`.

Тесты: `tests/test_api.py` (30 тестов, входят в CI). В CI настоящей модели нет, поэтому тесты обучают на
`tests/fixtures/train_sample.csv` маленькую модель того же типа и подставляют её через `MODEL_PATH`.
Проверка контейнера на 5000 поездках из `test.csv`: вероятности совпадают с выходом стадии `predict`
(разница ≤ 1e-16).

---

# Лабораторная работа №7. Логирование инференса и мониторинг сдвигов распределений

```
 клиенты ──► API (FastAPI) ──► журнал запросов logs/requests.jsonl ──► монитор (Evidently) ──┐
               │  /metrics                                         эталон: holdout (DVC)       │ /metrics
               └──────────────────────────► Prometheus ◄──────────────────────────────────────┘
                                                 │
                                              Grafana  (дашборд «Taxi: инференс и сдвиги»)
```

**Логирование запросов** (`app/telemetry.py`). Каждая предсказанная поездка — одна JSON-строка в журнале:
время, `request_id` (заголовок `X-Request-ID`), входные поля, вероятность, решение, время инференса, хэш модели.
Отклонённые запросы (422) пишутся с полями и типами ошибок. Журнал ротируется (20 МБ × 3 файла).
Метрики API на `/metrics`: запросы по пути и коду ответа, время ответа (гистограмма), прогнозы по классам,
распределение вероятности, ошибки валидации по полям.

**Мониторинг сдвигов** (`monitoring/drift_service.py`, расчёт — `src/drift.py`). Раз в `interval_sec` сервис
берёт последние `window_size` (500) прогнозов из журнала, строит для них те же 12 колонок, что и для эталона
(входные поля, час, день недели, расстояние и вероятность аномалии — сдвиг прогнозов), и сравнивает с эталоном
отчётом Evidently `DataDriftPreset`. Эталон — 5000 строк holdout с прогнозом модели (стадия DVC `reference`).
Методы: нормированное расстояние Вассерштейна для числовых колонок и Йенсена–Шеннона для категориальных,
порог 0.1; набор данных считается сдвинувшимся, если сдвинулась половина колонок. Результат: метрики на
`/metrics`, JSON на `/drift`, HTML-отчёт Evidently на `/report`.

На окне без сдвига ложных срабатываний для набора целиком нет, для отдельных колонок — около 7 % окон по 500
запросов (на окне 300 — 73 %), поэтому дрейф не считается, пока в журнале меньше 500 прогнозов.

## Запуск стенда

```bash
dvc pull                                   # модель и эталон (или dvc repro)
docker compose up --build -d               # api, monitor, prometheus, grafana
python scripts/simulate_traffic.py --mode normal  --rps 20 --duration 180 --invalid 0.03
python scripts/simulate_traffic.py --mode airport --rps 20 --duration 150    # сдвиг: ночью в аэропорт JFK
python scripts/simulate_traffic.py --mode groups  --rps 20 --duration 150    # сдвиг: 4–6 пассажиров
docker compose down                        # остановить (журнал и история метрик остаются в томах)
```

| Сервис | Адрес |
|---|---|
| API (Swagger) | http://127.0.0.1:8000/docs |
| Монитор: последний результат / отчёт Evidently | http://127.0.0.1:8001/drift, http://127.0.0.1:8001/report |
| Prometheus | http://127.0.0.1:9090 |
| Grafana (без входа, только просмотр) | http://127.0.0.1:3000 |

Дашборд генерируется скриптом `monitoring/grafana/make_dashboard.py`; CI проверяет, что JSON в репозитории
совпадает с генератором, и что `docker-compose.yml` корректен. Тесты: `tests/test_monitoring.py`.

---

# Лабораторная работа №8. Data/Concept Drift и замкнутый контур CD4ML

```
 поток ──► API ──► журнал ──► монитор: data drift (Evidently) + качество модели по /feedback (concept drift)
            ▲                        │ метрики
            │ /admin/reload          ▼
            │               Prometheus: правила алертов ──► Alertmanager ──► trainer (POST /alerts)
            │                                                                   │ переобучение, сравнение
            └────────────── новая модель, порог и эталон в ./runtime ◄──────────┘ champion / challenger
```

* **Concept drift.** Фактическая длительность поездки приходит в `POST /feedback`. Монитор сопоставляет её с
  прогнозом по `id` и считает recall, precision, F1 и PR-AUC текущей модели на последних 3000 размеченных
  поездках (`/performance`, метрика `model_performance`); при < 20 реальных аномалиях в окне метрика скрыта.
* **Алерты** (`monitoring/prometheus/alerts.yml`): `DataDriftDetected` (доля сдвига ≥ 0.3 дольше минуты),
  `ModelRecallDegraded` (recall < 0.7 дольше минуты) — оба с меткой `trigger_retrain="true"`;
  `HighValidationErrorRate` (> 5 % запросов 422), `HighLatencyP95`, `APIDown`, `DriftMonitorStale`.
  Alertmanager отправляет все алерты вебхуком в сервис переобучения.
* **Continuous Training** (`ct/trainer_service.py`, логика — `src/retrain.py`). По алерту с
  `trigger_retrain="true"` берёт последние 3000 поездок с ответом, делит их по времени на fit / calib / test,
  обучает challenger на fit + истории (стадия DVC `ct_base`, свежие поездки весят в 10 раз больше), подбирает
  порог на calib (recall ≥ 0.9) и сравнивает с champion на test по PR-AUC. Если прирост ≥ 0.02 — сохраняет
  `runtime/models/model_vN.joblib`, атомарно подменяет текущую модель, порог и эталон монитора и вызывает
  `POST /admin/reload` у API (модель меняется без перезапуска). Каждая попытка — в `runtime/registry.jsonl`;
  после выкатки пауза 5 минут (на демонстрационном стенде 2), после отклонённой попытки — 90 секунд.
  Если challenger не лучше, а текущая модель на свежих данных держит recall ≥ 0.8, сдвиг признаётся
  безвредным: модель остаётся, обновляется только эталон монитора (результат `rebaselined`).

## Стресс-тест

```bash
docker compose up --build -d
python scripts/stress_test.py          # ~12 минут; протокол: reports/stress_test/stress_test_*.md
```

Фазы: обычный поток → «испорченный» поток при повышенной нагрузке (длительность поездок от 2 км ×3 — concept
drift; 30 % поездок ночью в аэропорт — data drift; 8 % запросов нарушают контракт) → тот же сдвиг без
испорченных запросов. Скрипт сам проверяет: в норме алертов нет; срабатывают алерты concept drift, data drift и
ошибок валидации; алерт запускает переобучение; новая модель выкачена и загружена в API; recall восстановился
и алерты сняты; ошибок 5xx нет, p95 < 500 мс.

| Сервис | Адрес |
|---|---|
| Переобучение: версия, история | http://127.0.0.1:8002/status |
| Качество модели | http://127.0.0.1:8001/performance |
| Алерты Prometheus / Alertmanager | http://127.0.0.1:9090/alerts, http://127.0.0.1:9093 |

# Bot detector (You Are Bot!)

Сервис получает реплики диалога по одной и после каждой возвращает вероятность того, что каждый из уже писавших участников — бот.

## Модель

Каждый диалог даёт две строки (участник 0 и 1). Признаки участника:

* **взаимодействие с собеседником**: эхо (дословный повтор предыдущей реплики собеседника), вхождение реплики собеседника в свою, повтор вида `X\n\nX`, повтор собственных реплик, Jaccard по символьным триграммам с предыдущей репликой, отношение длин, реплики подряд, обвинения в «боте» со стороны собеседника;
* **стилистика**: длины, регистр, пунктуация, латиница/кириллица, цифры, эмодзи, markdown;
* **текст**: TF-IDF по символьным n-граммам (1–5) своих реплик и реплик собеседника.

Ансамбль: `0.25·LogReg(TF-IDF + признаки) + 0.25·HistGB(признаки) + 0.5·стекинг HistGB(признаки + OOF-логит текстовой LogReg)`.

**CV (GroupKFold по диалогам, 5 фолдов): logloss = 0.141.**

## Сервис

* `GET /health` — 200, когда модель загружена и Redis доступен.
* `POST /predict` — `{dialog_id, message_index, participant_index, text}` → `{dialog_id, message_index, predictions: [{participant_index, is_bot}]}`.

История диалогов хранится в Redis (`HSETNX` по `message_index`), поэтому несколько воркеров uvicorn работают с общим состоянием, а ретрай не попадает в историю дважды. Ответ считается только по репликам с индексом ≤ `message_index`, так что повтор даёт тот же ответ. Модель детерминирована, поэтому один и тот же диалог под разными `dialog_id` получает одинаковые вероятности. На некорректный запрос сервис отвечает 422.

Веса при старте контейнера скачиваются из S3 (`S3_BUCKET` / `S3_MODEL_KEY` из `.env`, ключи `AWS_*` передаёт грейдер).

## Запуск

```bash
cd project
PORT=8000 AWS_ENDPOINT_URL=... AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=... \
  docker compose -p bot -f compose.yaml up -d --build
curl localhost:8000/health
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"dialog_id":"d1","message_index":0,"participant_index":0,"text":"ну привет"}'
```

## Мониторинг (профиль `monitoring`)

```bash
PORT=8000 docker compose -p bot -f compose.yaml --profile monitoring up -d --build
```

| Сервис | Адрес | Что делает |
|---|---|---|
| Grafana | http://localhost:3000 (admin/admin, просмотр без логина) | дашборд «Bot detector»: RPS, p50/p95/p99, 4xx/5xx, кеш, инференс, распределения входа и предсказаний, дрейф |
| Prometheus | http://localhost:9090 | сбор метрик API (`/metrics`) и монитора, правила алертов `monitoring/prometheus/alerts.yml` |
| Alertmanager | http://localhost:9093 | маршрутизация алертов → webhook монитора (лог + Telegram при `TELEGRAM_BOT_TOKEN`/`TELEGRAM_CHAT_ID`) |
| monitor | :9101 внутри сети | раз в `DRIFT_INTERVAL_SECONDS` (300 с) считает PSI 60 признаков и предсказаний по завершённым диалогам из Redis относительно `monitoring/reference.json` |

Порты меняются переменными `GRAFANA_PORT`, `PROMETHEUS_PORT`, `ALERTMANAGER_PORT`. Без `--profile monitoring` поднимаются только `api` и `redis`.

## NVIDIA Triton (профиль `triton`)

```bash
PORT=8000 docker compose -p bot -f compose.yaml --profile triton up -d --build   # можно вместе с --profile monitoring
curl localhost:8010/v2/models/bot_head        # Triton: метаданные модели
curl localhost:8001/health                    # API, который считает модель через Triton
```

* `triton-export` (одноразовый): скачивает веса из S3, строит ONNX-граф числовой части ансамбля, сверяет его со sklearn и кладёт model repository (`bot_head/config.pbtxt`, `bot_head/1/model.onnx`) в volume `triton-models`.
* `triton` — `nvcr.io/nvidia/tritonserver:24.10-py3`, бэкенд onnxruntime, 2 CPU-инстанса модели, GPU не нужен. Образ большой (~15 ГБ).
* `api-triton` — тот же API на порту `TRITON_API_PORT` (8001) с `TRITON_URL=http://triton:8000`: признаки и TF-IDF считает сам и отправляет их Triton в разреженном виде (~15 КБ на запрос), Triton возвращает вероятности. Если Triton недоступен, ответ считается локально (метрика `triton_requests_total{result="fallback"}`, алерт `TritonFallback`).

Основной `api` (порт `PORT`) от Triton не зависит — проверка грейдером идёт как раньше.

## Обучение

Данные соревнования положите в `project/data/` (`train.json`, `ytrain.csv`, `test.json`, `ytest.csv`).

```bash
cd project
pip install -r training/requirements.txt
python training/train.py --data data --out model.joblib --cv --submission submission.csv
python training/build_reference.py --data data --model model.joblib --out monitoring/reference.json
python training/export_onnx.py --model model.joblib --out model.onnx --data data   # ONNX + сверка с sklearn
python -m app.onnx_export --model model.joblib --repo model_repository              # model repository для Triton
aws s3 cp model.joblib s3://culab-student-files/users/<логин>/bot-detector/model.joblib --endpoint-url "$AWS_ENDPOINT_URL"
```

Версии `numpy` / `scipy` / `scikit-learn` при обучении должны совпадать с `requirements.txt`, иначе pickle может не загрузиться.

## Зависимости

* `requirements.txt` — прямые зависимости сервиса; `requirements.lock` — полный список с транзитивными (ставится в Docker).
* `training/requirements.txt` — обучение и ONNX; `requirements-dev.txt` / `requirements-dev.lock` — тесты и линтер.
* Образы: `python:3.12.8-slim`, `redis:7.4.1-alpine`, `prom/prometheus:v2.55.1`, `prom/alertmanager:v0.27.0`, `grafana/grafana:11.3.1`.

## Тесты и CI

```bash
pip install -r requirements-dev.lock
pytest --cov=app --cov=training      # 84 теста, покрытие ~98%; реальные веса не нужны
ruff check .
```

`.gitlab-ci.yml` (в корне репозитория): ruff, проверка compose / правил Prometheus / Alertmanager → pytest с порогом покрытия 80% →
сборка и push образа в GitLab Registry → ручной деплой по SSH; по расписанию — экспорт весов из S3 в ONNX / model repository Triton со сверкой.

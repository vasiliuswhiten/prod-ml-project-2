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

## Обучение

Данные соревнования положите в `project/data/` (`train.json`, `ytrain.csv`, `test.json`, `ytest.csv`).

```bash
cd project
pip install -r requirements.txt pandas
python training/train.py --data data --out model.joblib --cv --submission submission.csv
aws s3 cp model.joblib s3://culab-student-files/users/<логин>/bot-detector/model.joblib --endpoint-url "$AWS_ENDPOINT_URL"
```

Версии `numpy` / `scipy` / `scikit-learn` при обучении должны совпадать с `requirements.txt`, иначе pickle может не загрузиться.

Тесты контракта: `MODEL_PATH=model.joblib DATA=data python tests/test_api.py`.

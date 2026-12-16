"""Контракт API: формат ответа, 4xx на мусор, идемпотентность ретраев, одинаковые ответы
для одного диалога под разными id, метрики.

Использует маленькую модель из conftest; если задан DATA с test.json — гоняет реальные диалоги.
"""
import json
import os
import random
import uuid

import pytest
from fastapi.testclient import TestClient

from app import main

BAD = [{}, {"dialog_id": "x"},
       {"dialog_id": "x", "message_index": -1, "participant_index": 0, "text": ""},
       {"dialog_id": "x", "message_index": 0, "participant_index": 2, "text": ""},
       {"dialog_id": "", "message_index": 0, "participant_index": 0, "text": ""},
       {"dialog_id": "x" * 65, "message_index": 0, "participant_index": 0, "text": ""},
       {"dialog_id": "x", "message_index": "a", "participant_index": 0, "text": ""},
       {"dialog_id": "x", "message_index": "1", "participant_index": 0, "text": ""},
       {"dialog_id": "x", "message_index": 1.0, "participant_index": 0, "text": ""},
       {"dialog_id": 5, "message_index": 0, "participant_index": 0, "text": ""},
       {"dialog_id": "x", "message_index": 0, "participant_index": True, "text": ""},
       {"dialog_id": "x", "message_index": 0, "participant_index": 0, "text": None},
       {"dialog_id": "x", "message_index": 0, "participant_index": 0, "text": "a" * 100_001}]


@pytest.fixture(params=["memory", "redis"])
def client(request, model_path, monkeypatch):
    monkeypatch.setattr(main, "MODEL_PATH", model_path)
    monkeypatch.setattr(main, "cache", main.LRU(1000))
    if request.param == "redis":
        request.getfixturevalue("fake_redis")
        monkeypatch.setenv("REDIS_URL", "redis://fake")
    else:
        monkeypatch.delenv("REDIS_URL", raising=False)
    with TestClient(main.app) as c:
        yield c


def _dialogs(dataset):
    path = os.path.join(os.getenv("DATA", "data"), "test.json")
    if os.path.exists(path):
        raw = json.load(open(path, encoding="utf-8"))
        return [[(m["participant_index"], m["text"]) for m in sorted(v, key=lambda m: m["message"])]
                for v in list(raw.values())[:40]]
    return dataset[0][:40]


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


@pytest.mark.parametrize("body", BAD)
def test_bad_requests_4xx(client, body):
    r = client.post("/predict", json=body)
    assert 400 <= r.status_code < 500, (body, r.status_code)


def test_broken_json_4xx(client):
    r = client.post("/predict", content=b"not json", headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert client.get("/health").status_code == 200


def test_contract_idempotency_and_same_dialog_two_ids(client, dataset, tiny_model):
    dialogs = _dialogs(dataset)
    streams = [[str(uuid.uuid4()), msgs, 0] for msgs in dialogs for _ in range(2)]
    rnd = random.Random(0)
    finals = {}
    active = list(range(len(streams)))
    while active:
        k = rnd.choice(active)
        did, msgs, pos = streams[k]
        p, text = msgs[pos]
        body = {"dialog_id": did, "message_index": pos, "participant_index": p, "text": text, "extra": 1}
        r = client.post("/predict", json=body)
        assert r.status_code == 200, r.text
        js = r.json()
        assert js["dialog_id"] == did and js["message_index"] == pos
        written = sorted({q for q, _ in msgs[:pos + 1]})
        assert [x["participant_index"] for x in js["predictions"]] == written
        assert all(0 <= x["is_bot"] <= 1 for x in js["predictions"])
        if rnd.random() < 0.3:
            assert client.post("/predict", json=body).json() == js  # ретрай
        streams[k][2] += 1
        if pos + 1 == len(msgs):
            active.remove(k)
            finals.setdefault(k // 2, []).append(js["predictions"])
    for a, b in finals.values():
        assert a == b


def test_late_retry_answers_from_prefix(client):
    """Ретрай старой реплики после новых отвечает по истории до неё включительно."""
    did = "late"
    first = client.post("/predict", json={"dialog_id": did, "message_index": 0, "participant_index": 0,
                                          "text": "привет"}).json()
    client.post("/predict", json={"dialog_id": did, "message_index": 1, "participant_index": 1,
                                  "text": "Здравствуйте!"})
    again = client.post("/predict", json={"dialog_id": did, "message_index": 0, "participant_index": 0,
                                          "text": "привет"}).json()
    assert again == first


def test_metrics_endpoint(client):
    client.post("/predict", json={"dialog_id": "m", "message_index": 0, "participant_index": 0, "text": "hi"})
    client.post("/predict", json={"dialog_id": "m", "message_index": 0, "participant_index": 0, "text": "hi"})
    client.post("/predict", json={})
    client.get("/unknown")
    text = client.get("/metrics").text
    for name in ("http_requests_total", "http_request_duration_seconds_bucket", "predict_cache_total",
                 "prediction_is_bot_bucket", "message_length_chars_bucket", "dialog_messages_bucket",
                 "model_inference_seconds_bucket", "model_loaded"):
        assert name in text, name
    assert 'handler="/predict",status="422"' in text
    assert 'handler="other"' in text
    assert 'result="hit"' in text


def test_health_503_when_store_down(client, monkeypatch):
    def boom():
        raise ConnectionError("redis down")
    monkeypatch.setattr(main.state["store"], "ping", boom)
    assert client.get("/health").status_code == 503
    monkeypatch.setitem(main.state, "model", None)
    assert client.get("/health").status_code == 503


def test_lru_eviction():
    c = main.LRU(2)
    c.put("a", 1)
    c.put("b", 2)
    assert c.get("a") == 1  # a стал свежим
    c.put("c", 3)
    assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3

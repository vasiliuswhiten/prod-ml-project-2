"""Проверка контракта: MODEL_PATH=... DATA=... python -m pytest tests  (или python tests/test_api.py)."""
import json
import os
import random
import sys
import uuid

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fastapi.testclient import TestClient  # noqa: E402

from app import main  # noqa: E402

DATA = os.getenv("DATA", "data")


def run():
    if os.getenv("FAKEREDIS"):
        import fakeredis
        from app import storage
        srv = fakeredis.FakeServer()
        storage.RedisStore.__init__ = lambda self, url: setattr(self, "r", fakeredis.FakeRedis(server=srv))
        os.environ["REDIS_URL"] = "redis://fake"
    with TestClient(main.app) as c:
        assert c.get("/health").status_code == 200
        # некорректные запросы -> 4xx
        bad = [{}, {"dialog_id": "x"}, {"dialog_id": "x", "message_index": -1, "participant_index": 0, "text": ""},
               {"dialog_id": "x", "message_index": 0, "participant_index": 2, "text": ""},
               {"dialog_id": "x" * 65, "message_index": 0, "participant_index": 0, "text": ""},
               {"dialog_id": "x", "message_index": "a", "participant_index": 0, "text": ""},
               {"dialog_id": "x", "message_index": 0, "participant_index": 0, "text": None},
               {"dialog_id": "x", "message_index": 0, "participant_index": 0, "text": "a" * 100_001}]
        for b in bad:
            r = c.post("/predict", json=b)
            assert 400 <= r.status_code < 500, (b, r.status_code)
        assert c.post("/predict", content=b"not json", headers={"content-type": "application/json"}).status_code == 422
        assert c.get("/health").status_code == 200

        test = json.load(open(os.path.join(DATA, "test.json"), encoding="utf-8"))
        items = list(test.items())[:60]
        # каждый диалог дважды под разными id, вперемешку; плюс ретраи
        streams = []
        for d, msgs in items:
            msgs = sorted(msgs, key=lambda m: m["message"])
            for _ in range(2):
                streams.append((d, str(uuid.uuid4()), msgs, 0))
        finals = {}
        rnd = random.Random(0)
        active = list(range(len(streams)))
        while active:
            k = rnd.choice(active)
            d, did, msgs, pos = streams[k]
            m = msgs[pos]
            body = {"dialog_id": did, "message_index": pos, "participant_index": m["participant_index"], "text": m["text"]}
            r = c.post("/predict", json=body)
            assert r.status_code == 200, r.text
            js = r.json()
            assert js["dialog_id"] == did and js["message_index"] == pos
            written = sorted({x["participant_index"] for x in msgs[:pos + 1]})
            assert [p["participant_index"] for p in js["predictions"]] == written
            assert all(0 <= p["is_bot"] <= 1 for p in js["predictions"])
            if rnd.random() < 0.3:  # ретрай
                assert c.post("/predict", json=body).json() == js
            streams[k] = (d, did, msgs, pos + 1)
            if pos + 1 == len(msgs):
                active.remove(k)
                finals.setdefault(d, []).append(js["predictions"])
        for d, (a, b) in finals.items():
            for x, y in zip(a, b):
                assert abs(x["is_bot"] - y["is_bot"]) <= 1e-3
        print("OK:", len(finals), "dialogs checked")


def test_api():
    run()


if __name__ == "__main__":
    run()

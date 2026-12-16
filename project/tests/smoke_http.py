"""Проверка запущенного сервиса по HTTP, как это делает грейдер.

    python tests/smoke_http.py --url http://localhost:8000 --data data --dialogs 100

Нужны только стандартная библиотека Python и data/test.json (+ data/ytrain.csv/train.json для logloss).
"""
import argparse
import json
import math
import os
import random
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor

# не ходить через системный прокси (на Windows urllib берёт его из настроек ОС)
urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))


def post(url, body, raw=None):
    data = raw if raw is not None else json.dumps(body).encode()
    req = urllib.request.Request(url + "/predict", data=data, headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, None


def run_dialog(url, msgs, did, rnd):
    js = None
    for i, m in enumerate(msgs):
        body = {"dialog_id": did, "message_index": i, "participant_index": m["participant_index"], "text": m["text"]}
        code, js = post(url, body)
        assert code == 200, (did, i, code)
        assert js["dialog_id"] == did and js["message_index"] == i, js
        written = sorted({x["participant_index"] for x in msgs[: i + 1]})
        assert [p["participant_index"] for p in js["predictions"]] == written, js
        assert all(0 <= p["is_bot"] <= 1 for p in js["predictions"]), js
        if rnd.random() < 0.2:
            code2, js2 = post(url, body)
            assert code2 == 200 and js2 == js, ("retry mismatch", js, js2)
    return {p["participant_index"]: p["is_bot"] for p in js["predictions"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--data", default="data")
    ap.add_argument("--dialogs", type=int, default=100)
    ap.add_argument("--split", default="train", help="train — посчитать logloss по ytrain.csv")
    a = ap.parse_args()

    with urllib.request.urlopen(a.url + "/health", timeout=10) as r:
        assert r.status == 200
    print("health OK")

    for bad in [{}, {"dialog_id": "x", "message_index": -1, "participant_index": 0, "text": ""},
                {"dialog_id": "x", "message_index": 0, "participant_index": 5, "text": ""}]:
        code, _ = post(a.url, bad)
        assert 400 <= code < 500, (bad, code)
    assert 400 <= post(a.url, None, raw=b"{broken")[0] < 500
    print("invalid requests -> 4xx OK")

    raw = json.load(open(os.path.join(a.data, f"{a.split}.json"), encoding="utf-8"))
    items = list(raw.items())[: a.dialogs]
    jobs = []
    for d, msgs in items:
        msgs = sorted(msgs, key=lambda m: m["message"])
        jobs += [(d, msgs, str(uuid.uuid4())), (d, msgs, str(uuid.uuid4()))]  # один диалог под двумя id
    random.Random(0).shuffle(jobs)
    t0 = time.time()
    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(lambda j: (j[0], run_dialog(a.url, j[1], j[2], random.Random(j[2]))), jobs))
    print(f"{len(jobs)} dialogs in {time.time() - t0:.1f}s")
    finals = {}
    for d, pr in res:
        finals.setdefault(d, []).append(pr)
    for d, (x, y) in finals.items():
        assert all(abs(x[p] - y[p]) <= 1e-3 for p in x), (d, x, y)
    print("same dialog under different ids -> same answer OK")

    ypath = os.path.join(a.data, "ytrain.csv")
    if a.split == "train" and os.path.exists(ypath):
        import csv
        lab = {(r["dialog_id"], int(r["participant_index"])): int(r["is_bot"]) for r in csv.DictReader(open(ypath))}
        ll = [-(lab[(d, p)] * math.log(q) + (1 - lab[(d, p)]) * math.log(1 - q))
              for d, (x, _) in finals.items() for p, q in x.items()]
        print(f"logloss on {len(finals)} train dialogs (модель их видела, оценка оптимистичная): "
              f"{sum(ll) / len(ll):.4f}")
    print("ALL OK")


if __name__ == "__main__":
    main()

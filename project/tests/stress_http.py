"""Нагрузочный тест по сценарию грейдера стресс-теста.

    python tests/stress_http.py --url http://localhost:8000 --data data --stages 10,50,100 --duration 60

1) по одному проигрывает N диалогов и запоминает ответ на последнюю реплику;
2) для каждой ступени C одновременных чатов в течение duration секунд проигрывают те же
   диалоги под новыми dialog_id; каждый запрос — новое соединение, таймаут 5 с.
Проверяет: нет 5xx/обрывов/ответов > 5 с, p95 ниже порога, итоговые вероятности совпадают (±0.001).
"""
import argparse
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
import uuid

urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
P95_LIMIT_MS = {10: 500, 50: 1500, 100: 3100}


def post(url, body, timeout=5):
    req = urllib.request.Request(url + "/predict", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json", "connection": "close"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def play(url, msgs, did, lat=None):
    js = None
    for i, m in enumerate(msgs):
        body = {"dialog_id": did, "message_index": i, "participant_index": m["participant_index"], "text": m["text"]}
        t0 = time.perf_counter()
        js = post(url, body)
        if lat is not None:
            lat.append(time.perf_counter() - t0)
    return {p["participant_index"]: p["is_bot"] for p in js["predictions"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--data", default="data")
    ap.add_argument("--dialogs", type=int, default=120)
    ap.add_argument("--stages", default="10,50,100")
    ap.add_argument("--duration", type=float, default=60)
    a = ap.parse_args()

    raw = json.load(open(os.path.join(a.data, "test.json"), encoding="utf-8"))
    dialogs = [sorted(v, key=lambda m: m["message"]) for v in list(raw.values())[: a.dialogs]]
    base = [play(a.url, d, str(uuid.uuid4())) for d in dialogs]
    print(f"baseline: {len(base)} dialogs")

    ok_all = True
    for C in [int(x) for x in a.stages.split(",")]:
        lat, errors, mismatches, done = [], [], [], [0]
        stop = time.time() + a.duration
        lock = threading.Lock()

        def chat(seed):
            rnd = random.Random(seed)
            while time.time() < stop:
                k = rnd.randrange(len(dialogs))
                try:
                    fin = play(a.url, dialogs[k], str(uuid.uuid4()), lat)
                except Exception as e:  # noqa: BLE001
                    with lock:
                        errors.append(repr(e)[:200])
                    continue
                with lock:
                    done[0] += 1
                    if any(abs(fin[p] - base[k][p]) > 1e-3 for p in base[k]):
                        mismatches.append(k)

        ths = [threading.Thread(target=chat, args=(i,)) for i in range(C)]
        t0 = time.time()
        [t.start() for t in ths]
        [t.join() for t in ths]
        el = time.time() - t0
        ls = sorted(lat)
        p95 = ls[int(0.95 * (len(ls) - 1))] * 1000 if ls else float("inf")
        p50 = ls[len(ls) // 2] * 1000 if ls else float("inf")
        slow = sum(x > 5 for x in ls)
        try:
            with urllib.request.urlopen(a.url + "/health", timeout=5) as r:
                health = r.status
        except Exception as e:  # noqa: BLE001
            health = repr(e)
        ok = not errors and not mismatches and not slow and p95 <= P95_LIMIT_MS.get(C, 1e9) and health == 200
        ok_all &= ok
        print(f"[{'PASS' if ok else 'FAIL'}] {C} chats: {len(ls)} req in {el:.0f}s ({len(ls) / el:.0f} rps), "
              f"p50={p50:.0f}ms p95={p95:.0f}ms (limit {P95_LIMIT_MS.get(C)}), errors={len(errors)}, "
              f">5s={slow}, mismatches={len(mismatches)}, dialogs={done[0]}, health={health}")
        for e in errors[:5]:
            print("   ", e)
        if not ok:
            break
    print("ALL OK" if ok_all else "FAILED")


if __name__ == "__main__":
    main()

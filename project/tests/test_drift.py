import json
import urllib.request

import numpy as np
import pytest

from app import drift, monitor
from app.features import FEATURE_NAMES
from app.storage import RedisStore


def test_bins_histogram_psi():
    rnd = np.random.RandomState(0)
    ref = rnd.randn(5000)
    edges = drift.make_bins(ref)
    assert len(edges) == drift.N_BINS - 1
    share = drift.histogram(ref, edges)
    assert abs(sum(share) - 1) < 1e-9
    assert drift.psi(share, drift.histogram(rnd.randn(5000), edges)) < 0.02
    assert drift.psi(share, drift.histogram(rnd.randn(5000) + 1.5, edges)) > 0.5
    assert drift.make_bins([np.nan]) == []
    binary = drift.make_bins([0] * 70 + [1] * 30)  # бинарный признак: дубликаты границ схлопываются
    assert binary == sorted(set(binary)) and set(binary) <= {0.0, 1.0}
    assert drift.histogram([0] * 70 + [1] * 30, binary)[0] == 0.7


def test_reference_and_compare(tiny_model, dataset):
    dialogs = dataset[0]
    ref = drift.build_reference(dialogs, tiny_model)
    assert set(ref["features"]) == set(FEATURE_NAMES) and "prediction" in ref
    ref = json.loads(json.dumps(ref))  # переживает сериализацию в reference.json
    same = drift.compare(ref, dialogs, tiny_model)
    assert same["drifted_share"] == 0 and same["prediction_psi"] < 1e-6
    shifted = [[(p, t.upper() + " !!! " + t) for p, t in d[:1]] for d in dialogs]
    rep = drift.compare(ref, shifted, tiny_model)
    assert rep["drifted_share"] > 0.3 and rep["psi_max"] > 0.2
    assert drift.compare(ref, [], tiny_model) == {"sample_rows": 0, "sample_dialogs": 0, "features": {}}
    assert "prediction_psi" not in drift.compare(ref, dialogs, None)


def _fill_redis(fake_redis, dialogs, idle):
    store = RedisStore("redis://fake")
    for i, msgs in enumerate(dialogs):
        for j, (p, t) in enumerate(msgs):
            store.add(f"d{i}", j, p, t)
        fake_redis.expire(f"dlg:d{i}", store_ttl() - idle)


def store_ttl():
    from app.storage import TTL_SECONDS
    return TTL_SECONDS


def test_recent_dialogs_skips_active(fake_redis, dataset):
    dialogs = dataset[0][:6]
    _fill_redis(fake_redis, dialogs[:4], idle=120)  # завершённые
    _fill_redis(fake_redis, dialogs[4:], idle=0)  # ещё идут — но ключи d0, d1 перезапишутся
    got = monitor.recent_dialogs(fake_redis, idle_seconds=60, limit=100)
    assert len(got) == 2  # d2, d3: d0/d1 обновлены только что
    assert sorted(map(len, got)) == sorted(len(d) for d in dialogs[2:4])
    assert len(monitor.recent_dialogs(fake_redis, 60, limit=1)) == 1


def test_run_once_sets_metrics(fake_redis, dataset, tiny_model):
    dialogs = dataset[0]
    ref = drift.build_reference(dialogs, tiny_model)
    _fill_redis(fake_redis, dialogs, idle=120)
    rep = monitor.run_once(fake_redis, ref, tiny_model, idle_seconds=60)
    assert rep["sample_dialogs"] == len(dialogs)
    assert monitor.SAMPLE._value.get() == rep["sample_rows"]
    assert json.loads(fake_redis.get("drift:last_report"))["sample_rows"] == rep["sample_rows"]
    assert monitor.LAST_RUN._value.get() > 0


def test_run_once_error_is_counted(dataset):
    class Broken:
        def scan_iter(self, **kw):
            raise ConnectionError("redis down")
    before = monitor.RUNS.labels("error")._value.get()
    assert monitor.run_once(Broken(), {}, None) is None
    assert monitor.RUNS.labels("error")._value.get() == before + 1


def test_notify(monkeypatch):
    sent = []
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "1")
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, data, timeout: sent.append((url, data)))
    lines = monitor.notify({"alerts": [{"status": "firing", "labels": {"alertname": "HighLatencyP95"},
                                        "annotations": {"summary": "p95 = 700ms"}}]})
    assert lines == ["[FIRING] HighLatencyP95: p95 = 700ms"]
    assert len(sent) == 1 and b"HighLatencyP95" in sent[0][1]


@pytest.fixture
def server():
    srv = monitor.serve(0)
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _req(url, data=None):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(urllib.request.Request(url, data=data), timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_monitor_http(server, monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    assert _req(server + "/health") == (200, b"ok")
    code, body = _req(server + "/metrics")
    assert code == 200 and b"drift_runs_total" in body
    assert _req(server + "/nope")[0] == 404
    payload = json.dumps({"alerts": [{"status": "resolved", "labels": {"alertname": "ApiDown"}}]}).encode()
    assert _req(server + "/alerts", payload) == (200, b"ok")
    assert _req(server + "/alerts", b"{bad")[0] == 400
    assert _req(server + "/other", b"{}")[0] == 404
    assert b'alertname="ApiDown"' in _req(server + "/metrics")[1]

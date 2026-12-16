"""Triton: model repository, клиент KServe v2 (бинарные тензоры), fallback и API в режиме Triton.

Вместо настоящего tritonserver — маленький HTTP-сервер с тем же протоколом, внутри onnxruntime
выполняет сгенерированный model.onnx (как onnxruntime-бэкенд Triton).
"""
import copy
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main, metrics, onnx_export
from app.triton_client import DTYPES, TritonBotModel, TritonClient, TritonError, parse_response


@pytest.fixture(scope="module")
def repo(tiny_model, tmp_path_factory):
    d = tmp_path_factory.mktemp("repo")
    rep = onnx_export.write_repository(tiny_model, str(d), instances=3)
    assert rep["max_abs_diff"] < 1e-6
    return d


class FakeTriton:
    def __init__(self, onnx_path, json_output=False):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.json_output, self.fail, self.calls = json_output, False, 0
        fake = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"  # keep-alive, как у Triton

            def _send(self, code, body, headers=None):
                self.send_response(code)
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                self._send(200 if self.path == "/v2/models/bot_head/ready" else 404, b"")

            def do_POST(self):  # noqa: N802
                body = self.rfile.read(int(self.headers["Content-Length"]))
                fake.calls += 1
                if fake.fail or self.path != "/v2/models/bot_head/infer":
                    return self._send(400, b'{"error":"bad"}')
                hl = int(self.headers["Inference-Header-Content-Length"])
                req, pos, feeds = json.loads(body[:hl]), hl, {}
                for i in req["inputs"]:
                    size = i["parameters"]["binary_data_size"]
                    feeds[i["name"]] = np.frombuffer(body[pos:pos + size], DTYPES[i["datatype"]]).reshape(i["shape"])
                    pos += size
                out = self.server.sess.run(["is_bot"], feeds)[0]
                if fake.json_output:
                    js = {"outputs": [{"name": "is_bot", "datatype": "FP64", "shape": list(out.shape),
                                       "data": out.tolist()}]}
                    return self._send(200, json.dumps(js).encode(), {"Content-Type": "application/json"})
                hb = json.dumps({"outputs": [{"name": "is_bot", "datatype": "FP64", "shape": list(out.shape),
                                              "parameters": {"binary_data_size": out.nbytes}}]}).encode()
                self._send(200, hb + out.astype("<f8").tobytes(),
                           {"Inference-Header-Content-Length": str(len(hb)),
                            "Content-Type": "application/octet-stream"})

            def log_message(self, *a):
                pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.srv.sess = self.sess
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture
def triton(repo):
    t = FakeTriton(repo / "bot_head" / "1" / "model.onnx")
    yield t
    t.close()


def test_repository_layout(repo):
    cfg = (repo / "bot_head" / "config.pbtxt").read_text()
    assert 'backend: "onnxruntime"' in cfg and "max_batch_size: 0" in cfg and "count: 3" in cfg
    for name, _, _ in onnx_export.INPUTS:
        assert f'name: "{name}"' in cfg
    assert not list((repo / "bot_head" / "1").glob("*.tmp"))


def test_onnx_export_main(model_path, tmp_path):
    rep = onnx_export.main(["--model", model_path, "--repo", str(tmp_path), "--instances", "1"])
    assert rep["checked_dialogs"] == len(onnx_export.SAMPLE_DIALOGS)
    assert (tmp_path / "bot_head" / "1" / "model.onnx").exists()


def test_incompatible_vocab_rejected(tiny_model):
    m = copy.deepcopy(tiny_model)
    m.text.v1.vocabulary_ = dict(list(m.text.v1.vocabulary_.items())[:-1])
    with pytest.raises(ValueError):
        onnx_export.build_onnx(m)


def test_head_inputs_empty_text(tiny_model):
    x = tiny_model.head_inputs([[(0, "")]])
    assert x["tfidf_idx"].tolist() == [0] and x["tfidf_val"].tolist() == [0.0] and x["F"].shape == (2, 120)


def test_client_matches_sklearn(triton, tiny_model, dataset):
    c = TritonClient(triton.url)
    assert c.ready()
    dialogs = dataset[0][:15]
    got = c.infer(tiny_model.head_inputs(dialogs))["is_bot"].reshape(-1, 2)
    assert np.abs(got - tiny_model.predict_dialogs(dialogs)).max() < 1e-6
    # keep-alive: повторный запрос на том же соединении
    assert c.infer(tiny_model.head_inputs(dialogs[:1]))["is_bot"].shape == (2,)


def test_json_response_parsing(repo, tiny_model, dataset):
    t = FakeTriton(repo / "bot_head" / "1" / "model.onnx", json_output=True)
    try:
        got = TritonClient(t.url.replace("http://", "")).infer(tiny_model.head_inputs(dataset[0][:3]))["is_bot"]
        assert got.shape == (6,)
    finally:
        t.close()


def test_parse_response_binary():
    arr = np.array([0.1, 0.9])
    hb = json.dumps({"outputs": [{"name": "is_bot", "datatype": "FP64", "shape": [2],
                                  "parameters": {"binary_data_size": 16}}]}).encode()
    out = parse_response({"Inference-Header-Content-Length": str(len(hb))}, hb + arr.tobytes())
    assert out["is_bot"].tolist() == [0.1, 0.9]


def test_bot_model_and_fallback(triton, tiny_model, dataset):
    dialogs = dataset[0][:5]
    tm = TritonBotModel(tiny_model, TritonClient(triton.url))
    ok0 = metrics.TRITON.labels("ok")._value.get()
    fb0 = metrics.TRITON.labels("fallback")._value.get()
    assert np.abs(tm.predict_dialogs(dialogs) - tiny_model.predict_dialogs(dialogs)).max() < 1e-6
    assert metrics.TRITON.labels("ok")._value.get() == ok0 + 1
    triton.fail = True  # Triton отвечает ошибкой -> локальный расчёт, без 5xx
    with pytest.raises(TritonError):
        tm.client.infer(tiny_model.head_inputs(dialogs))
    assert np.array_equal(tm.predict_dialogs(dialogs), tiny_model.predict_dialogs(dialogs))
    assert metrics.TRITON.labels("fallback")._value.get() == fb0 + 1


def test_unreachable_triton(tiny_model):
    tm = TritonBotModel(tiny_model, TritonClient("http://127.0.0.1:9", timeout=0.2))
    assert not tm.wait_ready(timeout=0.3, step=0.1)
    assert tm.predict_dialogs([[(0, "привет")]]).shape == (1, 2)


def test_api_in_triton_mode(triton, model_path, monkeypatch, dataset, tiny_model):
    monkeypatch.setattr(main, "MODEL_PATH", model_path)
    monkeypatch.setattr(main, "TRITON_URL", triton.url)
    monkeypatch.setattr(main, "cache", main.LRU(100))
    monkeypatch.delenv("REDIS_URL", raising=False)
    msgs = dataset[0][0]
    with TestClient(main.app) as c:
        assert isinstance(main.state["model"], TritonBotModel)
        before = triton.calls
        for i, (p, t) in enumerate(msgs):
            js = c.post("/predict", json={"dialog_id": "tr", "message_index": i, "participant_index": p,
                                          "text": t}).json()
        assert triton.calls > before
        ref = tiny_model.predict_dialogs([msgs])[0]
        for x in js["predictions"]:
            assert abs(x["is_bot"] - ref[x["participant_index"]]) < 1e-5
        assert "triton_requests_total" in c.get("/metrics").text

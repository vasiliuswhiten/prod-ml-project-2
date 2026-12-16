"""Клиент NVIDIA Triton (протокол KServe v2 по HTTP, тензоры в бинарном виде) и модель-обёртка.

В режиме Triton (задан TRITON_URL) API считает признаки и TF-IDF сам (BotModel.head_inputs),
а числовую часть ансамбля — две LR, GB, стекинг, блендинг — выполняет Triton (модель bot_head,
ONNX, бэкенд onnxruntime). Если Triton недоступен, ответ считается локально тем же BotModel:
сервис деградирует по скорости, но не отдаёт 5xx (это видно по метрике triton_requests_total).

Бинарное расширение протокола: тело = JSON-заголовок + сырые байты тензоров подряд,
длина JSON — в заголовке Inference-Header-Content-Length.
"""
import http.client
import json
import logging
import threading
import time
import urllib.parse

import numpy as np

from . import metrics

log = logging.getLogger("uvicorn.error")

DTYPES = {"INT64": np.dtype("<i8"), "FP64": np.dtype("<f8"), "FP32": np.dtype("<f4"), "INT32": np.dtype("<i4")}
NP2TRITON = {np.dtype("int64"): "INT64", np.dtype("float64"): "FP64", np.dtype("float32"): "FP32",
             np.dtype("int32"): "INT32"}


class TritonError(RuntimeError):
    pass


class TritonClient:
    def __init__(self, url, model="bot_head", timeout=2.0):
        u = urllib.parse.urlparse(url if "://" in url else f"http://{url}")
        self.host, self.port = u.hostname, u.port or 8000
        self.model, self.timeout = model, timeout
        self._local = threading.local()  # keep-alive соединение на поток пула

    def _conn(self):
        c = getattr(self._local, "conn", None)
        if c is None:
            c = self._local.conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        return c

    def _request(self, method, path, body=None, headers=None):
        for attempt in (0, 1):  # одно переподключение, если сервер закрыл keep-alive
            c = self._conn()
            try:
                c.request(method, path, body=body, headers=headers or {})
                r = c.getresponse()
                return r.status, dict(r.getheaders()), r.read()
            except (http.client.HTTPException, OSError):
                c.close()
                self._local.conn = None
                if attempt:
                    raise
        raise AssertionError("unreachable")  # pragma: no cover

    def ready(self):
        try:
            return self._request("GET", f"/v2/models/{self.model}/ready")[0] == 200
        except OSError:
            return False

    def infer(self, inputs, outputs=("is_bot",)):
        """inputs: {имя: np.ndarray}. Возвращает {имя выхода: np.ndarray}."""
        arrays = [np.ascontiguousarray(v) for v in inputs.values()]
        header = {"inputs": [{"name": n, "shape": list(a.shape), "datatype": NP2TRITON[a.dtype],
                              "parameters": {"binary_data_size": a.nbytes}} for n, a in zip(inputs, arrays)],
                  "outputs": [{"name": n, "parameters": {"binary_data": True}} for n in outputs]}
        hb = json.dumps(header).encode()
        body = b"".join([hb] + [a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes() for a in arrays])
        status, headers, data = self._request(
            "POST", f"/v2/models/{self.model}/infer", body,
            {"Content-Type": "application/octet-stream", "Inference-Header-Content-Length": str(len(hb))})
        if status != 200:
            raise TritonError(f"triton {status}: {data[:300]!r}")
        return parse_response(headers, data)


def parse_response(headers, data):
    hl = {k.lower(): v for k, v in headers.items()}.get("inference-header-content-length")
    js = json.loads(data[:int(hl)] if hl else data)
    pos = int(hl) if hl else 0
    out = {}
    for o in js["outputs"]:
        dt = DTYPES[o["datatype"]]
        size = o.get("parameters", {}).get("binary_data_size")
        if size is not None:
            arr = np.frombuffer(data[pos:pos + size], dtype=dt)
            pos += size
        else:
            arr = np.asarray(o["data"], dtype=dt)
        out[o["name"]] = arr.reshape(o["shape"])
    return out


class TritonBotModel:
    """predict_dialogs как у BotModel: признаки локально, числовая часть — в Triton."""

    def __init__(self, model, client):
        self.model, self.client = model, client

    def wait_ready(self, timeout=300, step=2.0):
        t = time.time()
        while time.time() - t < timeout:
            if self.client.ready():
                return True
            time.sleep(step)
        return False

    def predict_dialogs(self, dialogs):
        t = time.perf_counter()
        try:
            p = self.client.infer(self.model.head_inputs(dialogs))["is_bot"]
            metrics.TRITON.labels("ok").inc()
            metrics.TRITON_LATENCY.observe(time.perf_counter() - t)
            return p.reshape(-1, 2)
        except Exception as e:  # noqa: BLE001
            metrics.TRITON.labels("fallback").inc()
            log.warning("triton failed, local fallback: %s", e)
            return self.model.predict_dialogs(dialogs)

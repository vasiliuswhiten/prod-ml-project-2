import hashlib
import json
import logging
import os
import time
from collections import OrderedDict
from threading import Lock
from typing import List

import joblib
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, field_validator

from . import metrics
from .storage import make_store

log = logging.getLogger("uvicorn.error")
MODEL_PATH = os.getenv("MODEL_PATH", "/models/model.joblib")
TRITON_URL = os.getenv("TRITON_URL", "")

app = FastAPI(title="Bot detector")
state = {"model": None, "store": None}


class LRU:
    """Кэш ответов модели по содержимому истории: грейдер повторяет одни и те же диалоги под новыми id."""

    def __init__(self, size=50_000):
        self.size, self.d, self.lock = size, OrderedDict(), Lock()

    def get(self, k):
        with self.lock:
            v = self.d.get(k)
            if v is not None:
                self.d.move_to_end(k)
            return v

    def put(self, k, v):
        with self.lock:
            self.d[k] = v
            self.d.move_to_end(k)
            if len(self.d) > self.size:
                self.d.popitem(last=False)


cache = LRU(int(os.getenv("CACHE_SIZE", "50000")))


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    dialog_id: StrictStr = Field(min_length=1, max_length=64)
    message_index: StrictInt = Field(ge=0)
    participant_index: StrictInt = Field(ge=0, le=1)  # StrictInt: true/false и "1" -> 422
    text: StrictStr = Field(max_length=100_000)

    @field_validator("text", mode="before")
    @classmethod
    def _clean_surrogates(cls, v):
        """Одиночные суррогаты (эмодзи, обрезанный по UTF-16, как делает JS) валидны в JSON, но pydantic
        их не принимает, а ответ 422 с ними не кодировался в UTF-8 -> 500. Заменяем их на U+FFFD."""
        if not isinstance(v, str):
            return v  # тип проверит StrictStr
        try:
            v.encode("utf-8")
            return v
        except UnicodeEncodeError:
            return v.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")


class Prediction(BaseModel):
    participant_index: int
    is_bot: float


class PredictResponse(BaseModel):
    dialog_id: str
    message_index: int
    predictions: List[Prediction]


@app.on_event("startup")
def load():
    state["store"] = make_store()
    model = joblib.load(MODEL_PATH).compile()
    if TRITON_URL:  # числовая часть ансамбля — в NVIDIA Triton, признаки и TF-IDF — здесь
        from .triton_client import TritonBotModel, TritonClient
        model = TritonBotModel(model, TritonClient(TRITON_URL, timeout=float(os.getenv("TRITON_TIMEOUT", "2"))))
        if not model.wait_ready(float(os.getenv("TRITON_WAIT_SECONDS", "300"))):
            log.warning("triton at %s is not ready, local fallback will be used", TRITON_URL)
    state["model"] = model
    state["model"].predict_dialogs([[(0, "привет"), (1, "привет")]])  # прогрев
    metrics.MODEL_LOADED.set(1)
    log.info("model loaded from %s (triton: %s)", MODEL_PATH, TRITON_URL or "off")


@app.get("/health")
def health():
    if state["model"] is None:
        raise HTTPException(503, "model not loaded")
    try:
        state["store"].ping()
    except Exception as e:  # noqa: BLE001
        raise HTTPException(503, f"store unavailable: {e}") from e
    return {"status": "ok"}


def _predict(req: PredictRequest) -> PredictResponse:
    hist = state["store"].add(req.dialog_id, req.message_index, req.participant_index, req.text)
    # ответ зависит только от реплик с индексом <= текущего: ретрай даёт тот же результат
    msgs = [hist[i] for i in sorted(hist) if i <= req.message_index]
    key = hashlib.sha1(json.dumps(msgs, ensure_ascii=False).encode()).digest()
    probs = cache.get(key)
    if probs is None:
        metrics.CACHE.labels("miss").inc()
        t = time.perf_counter()
        try:
            probs = state["model"].predict_dialogs([msgs])[0]
            metrics.INFERENCE.observe(time.perf_counter() - t)
            cache.put(key, probs)
        except Exception:  # noqa: BLE001 — не отдаём 500 на неожиданном входе; ответ детерминирован
            log.exception("model failed on dialog %s, answering 0.5", req.dialog_id)
            metrics.MODEL_ERRORS.inc()
            probs = [0.5, 0.5]
    else:
        metrics.CACHE.labels("hit").inc()
    written = sorted({p for p, _ in msgs})
    metrics.observe_request(req.text, len(msgs), [float(probs[p]) for p in written])
    return PredictResponse(
        dialog_id=req.dialog_id,
        message_index=req.message_index,
        predictions=[Prediction(participant_index=p, is_bot=round(float(probs[p]), 6)) for p in written],
    )


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    """422 с ASCII-экранированием: во входе могут быть символы, которые не кодируются в UTF-8
    (одиночные суррогаты в dialog_id и т.п.) — стандартный обработчик падал на них с 500."""
    body = json.dumps({"detail": exc.errors()}, ensure_ascii=True, default=str)
    return Response(body, status_code=422, media_type="application/json")


@app.middleware("http")
async def http_metrics(request: Request, call_next):
    t = time.perf_counter()
    status = 500
    try:
        resp = await call_next(request)
        status = resp.status_code
        return resp
    finally:
        h = metrics.handler_label(request.url.path)
        metrics.REQUESTS.labels(h, str(status)).inc()
        metrics.LATENCY.labels(h).observe(time.perf_counter() - t)


@app.get("/metrics")
def prometheus_metrics():
    body, ctype = metrics.render()
    return Response(body, media_type=ctype)


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    return await run_in_threadpool(_predict, req)

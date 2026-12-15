import logging
import os
from typing import List, Literal

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr

from .storage import make_store

log = logging.getLogger("uvicorn.error")
MODEL_PATH = os.getenv("MODEL_PATH", "/models/model.joblib")

app = FastAPI(title="Bot detector")
state = {"model": None, "store": None}


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    dialog_id: StrictStr = Field(min_length=1, max_length=64)
    message_index: StrictInt = Field(ge=0)
    participant_index: Literal[0, 1]
    text: StrictStr = Field(max_length=100_000)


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
    state["model"] = joblib.load(MODEL_PATH)
    state["model"].predict_dialogs([[(0, "привет"), (1, "привет")]])  # прогрев
    log.info("model loaded from %s", MODEL_PATH)


@app.get("/health")
def health():
    if state["model"] is None:
        raise HTTPException(503, "model not loaded")
    try:
        state["store"].ping()
    except Exception as e:  # noqa: BLE001
        raise HTTPException(503, f"store unavailable: {e}")
    return {"status": "ok"}


def _predict(req: PredictRequest) -> PredictResponse:
    hist = state["store"].add(req.dialog_id, req.message_index, req.participant_index, req.text)
    # ответ зависит только от реплик с индексом <= текущего: ретрай даёт тот же результат
    msgs = [hist[i] for i in sorted(hist) if i <= req.message_index]
    probs = state["model"].predict_dialogs([msgs])[0]
    written = sorted({p for p, _ in msgs})
    return PredictResponse(
        dialog_id=req.dialog_id,
        message_index=req.message_index,
        predictions=[Prediction(participant_index=p, is_bot=round(float(probs[p]), 6)) for p in written],
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    return await run_in_threadpool(_predict, req)

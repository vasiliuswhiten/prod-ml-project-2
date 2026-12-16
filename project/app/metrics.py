"""Метрики Prometheus для API.

uvicorn запускает несколько воркеров-процессов, поэтому метрики пишутся в режиме
multiprocess (PROMETHEUS_MULTIPROC_DIR), а /metrics в любом воркере отдаёт сумму по всем.
"""
import os

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    multiprocess,
)

KNOWN_HANDLERS = {"/predict", "/health", "/metrics"}

REQUESTS = Counter("http_requests_total", "HTTP-запросы по ручке и коду ответа", ["handler", "status"])
LATENCY = Histogram("http_request_duration_seconds", "Время обработки HTTP-запроса", ["handler"],
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 1.5, 2.5, 3.1, 5, 10))
INFERENCE = Histogram("model_inference_seconds", "Время инференса модели (промахи кеша)",
                      buckets=(0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1))
CACHE = Counter("predict_cache_total", "Обращения к кешу ответов модели", ["result"])
PREDICTION = Histogram("prediction_is_bot", "Отданные вероятности is_bot",
                       buckets=tuple(round(0.1 * i, 1) for i in range(1, 10)) + (1.0,))
MSG_CHARS = Histogram("message_length_chars", "Длина входящей реплики в символах",
                      buckets=(0, 5, 20, 50, 100, 200, 500, 1000, 3000, 10000))
DIALOG_LEN = Histogram("dialog_messages", "Число реплик в истории на момент запроса",
                       buckets=(1, 2, 4, 8, 16, 32, 64, 128, 256))
TRITON = Counter("triton_requests_total", "Запросы к Triton: ok или fallback на локальную модель", ["result"])
TRITON_LATENCY = Histogram("triton_request_seconds", "Время запроса к Triton (без признаков)",
                           buckets=(0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1, 2))
MODEL_ERRORS = Counter("model_errors_total", "Исключения модели (ответ 0.5 вместо 500)")
MODEL_LOADED = Gauge("model_loaded", "1, если модель загружена", multiprocess_mode="max")


def handler_label(path: str) -> str:
    return path if path in KNOWN_HANDLERS else "other"  # не плодим метки на произвольных путях


def observe_request(text: str, n_msgs: int, probs) -> None:
    MSG_CHARS.observe(len(text))
    DIALOG_LEN.observe(n_msgs)
    for p in probs:
        PREDICTION.observe(p)


def render():
    if os.getenv("PROMETHEUS_MULTIPROC_DIR"):
        reg = CollectorRegistry()
        multiprocess.MultiProcessCollector(reg)
    else:
        reg = REGISTRY
    return generate_latest(reg), CONTENT_TYPE_LATEST

# Стадии: base (зависимости) -> triton-export (+onnx, готовит model repository для Triton)
#                            -> api (сервис; последняя стадия — её собирает `docker build .`)
FROM python:3.12.8-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /srv
# requirements.lock — все зависимости вместе с транзитивными, с точными версиями
COPY requirements.lock .
RUN pip install -r requirements.lock

FROM base AS triton-export
RUN pip install onnx==1.17.0 onnxruntime==1.20.1 protobuf==5.29.1
COPY app ./app
# веса из S3 -> ONNX-граф (сверка с sklearn) -> /model_repository/bot_head/{config.pbtxt,1/model.onnx}
CMD ["sh", "-c", "python -m app.download && exec python -m app.onnx_export --repo /model_repository"]

FROM base AS api
ENV PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus
COPY app ./app
COPY monitoring/reference.json ./monitoring/reference.json

EXPOSE 8000
CMD ["sh", "-c", "python -m app.download && rm -rf \"$PROMETHEUS_MULTIPROC_DIR\" && mkdir -p \"$PROMETHEUS_MULTIPROC_DIR\" && exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers ${WORKERS:-$(python -c \"import os; print(min(os.cpu_count() or 2, 4))\")} --timeout-keep-alive 5"]

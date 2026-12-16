FROM python:3.12.8-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus
WORKDIR /srv
# requirements.lock — все зависимости вместе с транзитивными, с точными версиями
COPY requirements.lock .
RUN pip install -r requirements.lock
COPY app ./app
COPY monitoring/reference.json ./monitoring/reference.json

EXPOSE 8000
CMD ["sh", "-c", "python -m app.download && rm -rf \"$PROMETHEUS_MULTIPROC_DIR\" && mkdir -p \"$PROMETHEUS_MULTIPROC_DIR\" && exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers ${WORKERS:-$(python -c \"import os; print(min(os.cpu_count() or 2, 4))\")} --timeout-keep-alive 5"]

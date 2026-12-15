FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY app ./app

EXPOSE 8000
CMD ["sh", "-c", "python -m app.download && exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers ${WORKERS:-$(python -c \"import os; print(min(os.cpu_count() or 2, 4))\")} --timeout-keep-alive 5"]

# Сервис непрерывного обучения. Собирается из корня проекта:
#   docker build -f ct/Dockerfile -t taxi-trainer:0.8.0 .
# Перед сборкой нужны модель, эталон и история: dvc repro (или dvc pull).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10

WORKDIR /app

COPY requirements-trainer.txt .
RUN pip install -r requirements-trainer.txt

COPY params.yaml .
COPY src/__init__.py src/utils.py src/features.py src/train.py src/drift.py src/journal.py src/retrain.py src/
COPY ct/__init__.py ct/trainer_service.py ct/
# Стартовые артефакты: при первом запуске копируются в общий каталог RUNTIME_DIR
COPY models/final_model.joblib models/threshold.json models/
COPY monitoring/reference.parquet monitoring/ct_base.parquet monitoring/

RUN useradd --create-home --uid 10001 appuser
ENV RUNTIME_DIR=/app/runtime \
    REQUEST_LOG_PATH=/app/logs/requests.jsonl
USER appuser

EXPOSE 8002
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8002/health', timeout=3)"

CMD ["uvicorn", "ct.trainer_service:app", "--host", "0.0.0.0", "--port", "8002"]

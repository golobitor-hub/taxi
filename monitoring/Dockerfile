# Сервис мониторинга сдвигов (Evidently). Собирается из корня проекта:
#   docker build -f monitoring/Dockerfile -t taxi-drift-monitor:0.7.0 .
# Перед сборкой нужен эталон monitoring/reference.parquet: dvc repro reference (или dvc pull).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10

WORKDIR /app

COPY requirements-monitor.txt .
RUN pip install -r requirements-monitor.txt

COPY params.yaml .
COPY src/__init__.py src/utils.py src/features.py src/train.py src/drift.py src/journal.py src/retrain.py src/
COPY monitoring/__init__.py monitoring/drift_service.py monitoring/
COPY monitoring/reference.parquet monitoring/

RUN useradd --create-home --uid 10001 appuser && mkdir -p /app/monitoring/reports && chown appuser /app/monitoring/reports
ENV REQUEST_LOG_PATH=/app/logs/requests.jsonl
USER appuser

EXPOSE 8001
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/health', timeout=3)"

CMD ["uvicorn", "monitoring.drift_service:app", "--host", "0.0.0.0", "--port", "8001"]

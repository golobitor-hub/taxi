"""Логирование запросов инференса и метрики Prometheus.

Каждая предсказанная поездка пишется в JSON-лог (одна строка — один объект): входные поля, вероятность,
решение, время ответа, хэш модели. Отклонённые запросы (422) тоже пишутся — с полями и типами ошибок.
Этот лог читает сервис мониторинга сдвигов (monitoring/drift_service.py).

Путь к логу — переменная окружения REQUEST_LOG_PATH (по умолчанию logs/requests.jsonl). Файл ротируется
по размеру, поэтому не растёт бесконечно.
"""
import json
import logging
import os
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from prometheus_client import Counter, Gauge, Histogram

from src.utils import PROJECT_ROOT

# --- метрики Prometheus -------------------------------------------------------------------------------

REQUESTS = Counter("api_requests_total", "HTTP-запросы к API", ["endpoint", "method", "status"])
LATENCY = Histogram("api_request_latency_seconds", "Время обработки запроса", ["endpoint"],
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1, 2.5))
PREDICTIONS = Counter("api_predictions_total", "Предсказанные поездки", ["result"])
PROBABILITY = Histogram("api_anomaly_probability", "Распределение вероятности аномалии",
                        buckets=[i / 10 for i in range(1, 11)])
VALIDATION_ERRORS = Counter("api_validation_errors_total", "Ошибки валидации входных данных",
                            ["field", "error_type"])
MODEL_LOADED = Gauge("api_model_loaded", "1, если модель загружена", ["model_sha256"])
FEEDBACK = Counter("api_feedback_total", "Полученные фактические результаты поездок", ["actual"])
MODEL_RELOADS = Counter("api_model_reloads_total", "Перезагрузки модели без перезапуска сервиса", ["result"])

# --- журнал запросов ---------------------------------------------------------------------------------


def log_path() -> Path:
    return Path(os.environ.get("REQUEST_LOG_PATH", PROJECT_ROOT / "logs" / "requests.jsonl"))


_logger = None


def request_logger() -> logging.Logger:
    """Отдельный логгер без форматирования: в файл попадает ровно одна JSON-строка на событие."""
    global _logger
    path = log_path()
    if _logger is None or getattr(_logger, "path", None) != path:
        path.parent.mkdir(parents=True, exist_ok=True)
        logger = logging.getLogger(f"inference_requests:{path}")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        handler = RotatingFileHandler(path, maxBytes=20_000_000, backupCount=3, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.handlers = [handler]
        logger.path = path
        _logger = logger
    return _logger


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def log_predictions(request_id: str, endpoint: str, trips, predictions, latency_ms: float, model_sha: str):
    log = request_logger()
    for trip, pred in zip(trips, predictions, strict=True):
        PREDICTIONS.labels(result="anomaly" if pred.is_anomaly else "normal").inc()
        PROBABILITY.observe(pred.anomaly_probability)
        record = {"ts": _now(), "request_id": request_id, "endpoint": endpoint, "status": 200,
                  "input": trip.model_dump(mode="json"), "anomaly_probability": pred.anomaly_probability,
                  "is_anomaly": pred.is_anomaly, "latency_ms": round(latency_ms, 3), "model_sha256": model_sha}
        log.info(json.dumps(record, ensure_ascii=False))


def log_feedback(request_id: str, trip_id: str, trip_duration: int, is_anomaly: bool):
    FEEDBACK.labels(actual="anomaly" if is_anomaly else "normal").inc()
    record = {"ts": _now(), "request_id": request_id, "type": "feedback", "id": trip_id,
              "trip_duration": trip_duration}
    request_logger().info(json.dumps(record, ensure_ascii=False))


def log_rejected(request_id: str, endpoint: str, errors: list):
    fields = []
    for e in errors:
        field = ".".join(str(p) for p in e["loc"][1:] if not isinstance(p, int)) or "body"
        VALIDATION_ERRORS.labels(field=field, error_type=e["type"]).inc()
        value = e.get("input")
        if isinstance(value, dict | list) or len(str(value)) > 200:   # весь объект при пропущенном поле
            value = str(value)[:200]
        fields.append({"field": field, "type": e["type"], "input": value})
    record = {"ts": _now(), "request_id": request_id, "endpoint": endpoint, "status": 422, "errors": fields}
    request_logger().info(json.dumps(record, ensure_ascii=False, default=str))

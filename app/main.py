"""FastAPI-приложение: инференс модели аномальных поездок.

Запуск локально:  uvicorn app.main:app --reload       (документация: http://127.0.0.1:8000/docs)
Пути к модели можно переопределить переменными окружения MODEL_PATH и THRESHOLD_PATH,
путь к журналу запросов — REQUEST_LOG_PATH. Метрики Prometheus: GET /metrics.
"""
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app import __version__, telemetry
from app.predictor import Predictor
from app.schemas import BatchRequest, BatchResponse, Health, ModelInfo, Prediction, Trip
from src.utils import PROJECT_ROOT

log = logging.getLogger("uvicorn.error")

# Метки endpoint в метриках — только известные пути, чтобы случайные URL не плодили временные ряды
KNOWN_PATHS = {"/", "/health", "/model/info", "/predict", "/predict/batch", "/metrics", "/docs", "/openapi.json"}


def _paths() -> tuple[Path, Path]:
    model = Path(os.environ.get("MODEL_PATH", PROJECT_ROOT / "models" / "final_model.joblib"))
    threshold = Path(os.environ.get("THRESHOLD_PATH", PROJECT_ROOT / "models" / "threshold.json"))
    return model, threshold


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path, threshold_path = _paths()
    telemetry.MODEL_LOADED.clear()
    try:
        app.state.predictor = Predictor(model_path, threshold_path)
        sha = app.state.predictor.info.model_sha256
        telemetry.MODEL_LOADED.labels(model_sha256=sha).set(1)
        log.info("Модель загружена: %s (sha256 %s)", model_path, sha)
    except (FileNotFoundError, KeyError, ValueError) as e:
        # Сервис стартует, но /health сообщит о проблеме, а /predict вернёт 503
        app.state.predictor = None
        telemetry.MODEL_LOADED.labels(model_sha256="none").set(0)
        log.error("Модель не загружена: %s", e)
    log.info("Журнал запросов: %s", telemetry.log_path())
    yield


app = FastAPI(
    title="Taxi anomaly API",
    version=__version__,
    description="Предсказание аномально долгих (> 1 часа) поездок такси Нью-Йорка в момент посадки.",
    lifespan=lifespan,
)


@app.middleware("http")
async def observe(request: Request, call_next):
    """Идентификатор запроса, время ответа и счётчик запросов для каждого HTTP-вызова."""
    request.state.request_id = request.headers.get("X-Request-ID") or uuid4().hex[:16]
    start = perf_counter()
    response = await call_next(request)
    path = request.url.path if request.url.path in KNOWN_PATHS else "other"
    telemetry.LATENCY.labels(endpoint=path).observe(perf_counter() - start)
    telemetry.REQUESTS.labels(endpoint=path, method=request.method, status=str(response.status_code)).inc()
    response.headers["X-Request-ID"] = request.state.request_id
    return response


@app.exception_handler(RequestValidationError)
async def log_validation_error(request: Request, exc: RequestValidationError):
    if request.url.path.startswith("/predict"):
        telemetry.log_rejected(request.state.request_id, request.url.path, exc.errors())
    return await request_validation_exception_handler(request, exc)


def get_predictor(request: Request) -> Predictor:
    predictor = request.app.state.predictor
    if predictor is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    return predictor


def _predict_and_log(request: Request, trips: list[Trip], endpoint: str) -> list[Prediction]:
    predictor = get_predictor(request)
    start = perf_counter()
    preds = predictor.predict(trips)
    telemetry.log_predictions(request.state.request_id, endpoint, trips, preds,
                              (perf_counter() - start) * 1000, predictor.info.model_sha256)
    return preds


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health", response_model=Health, tags=["service"])
def health(request: Request):
    loaded = request.app.state.predictor is not None
    body = Health(status="ok" if loaded else "model_not_loaded", model_loaded=loaded, version=__version__)
    return JSONResponse(body.model_dump(), status_code=200 if loaded else 503)


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/model/info", response_model=ModelInfo, tags=["service"])
def model_info(request: Request) -> ModelInfo:
    return get_predictor(request).info


@app.post("/predict", response_model=Prediction, tags=["inference"])
def predict(trip: Trip, request: Request) -> Prediction:
    return _predict_and_log(request, [trip], "/predict")[0]


@app.post("/predict/batch", response_model=BatchResponse, tags=["inference"])
def predict_batch(batch: BatchRequest, request: Request) -> BatchResponse:
    preds = _predict_and_log(request, batch.trips, "/predict/batch")
    return BatchResponse(predictions=preds, n_anomalies=sum(p.is_anomaly for p in preds))

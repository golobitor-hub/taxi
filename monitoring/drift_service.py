"""Сервис мониторинга сдвигов: журнал запросов API -> Evidently -> метрики Prometheus.

Раз в interval_sec читает из журнала запросов (общий том с API) последние window_size успешных прогнозов,
строит для них те же колонки, что и для эталона (src.drift.monitoring_frame), и сравнивает распределения
с эталонной выборкой (стадия DVC reference). Результат:
  GET /metrics  — метрики для Prometheus (доля сдвинувшихся колонок, расстояние по каждой колонке, ...);
  GET /drift    — последний результат в JSON;
  GET /report   — HTML-отчёт Evidently по последнему окну.

Запуск: uvicorn monitoring.drift_service:app --port 8001
"""
import json
import logging
import os
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest

from src.drift import DRIFT_THRESHOLD, MONITORED, compute_drift, monitoring_frame
from src.features import make_features
from src.utils import PROJECT_ROOT, load_params

log = logging.getLogger("uvicorn.error")
CFG = load_params()["monitoring"]


def setting(name: str, default):
    return type(default)(os.environ.get(f"DRIFT_{name.upper()}", default))


LOG_PATH = Path(os.environ.get("REQUEST_LOG_PATH", PROJECT_ROOT / "logs" / "requests.jsonl"))
REFERENCE_PATH = Path(os.environ.get("REFERENCE_PATH", PROJECT_ROOT / CFG["reference_path"]))
REPORT_PATH = Path(os.environ.get("DRIFT_REPORT_PATH", PROJECT_ROOT / "monitoring" / "reports" / "drift_report.html"))
WINDOW = setting("window_size", int(CFG["window_size"]))
MIN_WINDOW = setting("min_window", int(CFG["min_window"]))
INTERVAL = setting("interval_sec", float(CFG["interval_sec"]))

# --- метрики -------------------------------------------------------------------------------------------
DRIFT_SHARE = Gauge("drift_share", "Доля сдвинувшихся колонок в последнем окне")
DRIFTED_COLUMNS = Gauge("drift_drifted_columns", "Число сдвинувшихся колонок")
DATASET_DRIFT = Gauge("drift_dataset_drift", "1, если доля сдвинувшихся колонок >= 0.5")
COLUMN_SCORE = Gauge("drift_column_score", "Расстояние между распределениями колонки и эталона", ["column", "method"])
COLUMN_DRIFTED = Gauge("drift_column_drifted", "1, если колонка сдвинулась", ["column"])
PREDICTION_MEAN = Gauge("drift_anomaly_probability_mean", "Средняя вероятность аномалии", ["dataset"])
WINDOW_ROWS = Gauge("drift_window_rows", "Запросов в окне")
THRESHOLD = Gauge("drift_threshold", "Порог расстояния для сдвига колонки")
LAST_RUN = Gauge("drift_last_run_timestamp_seconds", "Время последнего расчёта")
RUNS = Counter("drift_runs_total", "Расчёты дрейфа", ["status"])
THRESHOLD.set(DRIFT_THRESHOLD)


# --- чтение журнала ------------------------------------------------------------------------------------

def read_window(path: Path, n: int) -> list[dict]:
    """Последние n успешных прогнозов из журнала (с учётом файлов после ротации)."""
    files = sorted(path.parent.glob(path.name + ".*"), key=lambda p: -int(p.suffix[1:]) if p.suffix[1:].isdigit()
                   else 0) + [path]
    window = deque(maxlen=n)
    for f in files:
        if not f.exists():
            continue
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # строка, которую API ещё дописывает
                if rec.get("status") == 200 and "input" in rec:
                    window.append(rec)
    return list(window)


def window_frame(records: list[dict]) -> pd.DataFrame:
    raw = pd.DataFrame([r["input"] for r in records])
    raw["pickup_datetime"] = pd.to_datetime(raw["pickup_datetime"])
    return monitoring_frame(make_features(raw), [r["anomaly_probability"] for r in records])


# --- расчёт --------------------------------------------------------------------------------------------

class Monitor:
    def __init__(self):
        self.reference = pd.read_parquet(REFERENCE_PATH)
        PREDICTION_MEAN.labels(dataset="reference").set(self.reference["anomaly_probability"].mean())
        self.last = {"status": "waiting", "detail": "расчёта ещё не было"}
        self._stop = threading.Event()

    def run_once(self) -> dict:
        records = read_window(LOG_PATH, WINDOW)
        WINDOW_ROWS.set(len(records))
        LAST_RUN.set(time.time())
        if len(records) < MIN_WINDOW:
            RUNS.labels(status="skipped").inc()
            self.last = {"status": "waiting", "window_rows": len(records), "min_window": MIN_WINDOW,
                         "detail": f"нужно не меньше {MIN_WINDOW} прогнозов в журнале"}
            return self.last
        current = window_frame(records)
        result = compute_drift(self.reference, current)
        DRIFT_SHARE.set(result.drift_share)
        DRIFTED_COLUMNS.set(result.drifted_columns)
        DATASET_DRIFT.set(int(result.dataset_drift))
        COLUMN_SCORE.clear()
        for col, score in result.scores.items():
            COLUMN_SCORE.labels(column=col, method=result.methods[col]).set(score)
            COLUMN_DRIFTED.labels(column=col).set(int(score >= DRIFT_THRESHOLD))
        PREDICTION_MEAN.labels(dataset="current").set(current["anomaly_probability"].mean())
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = REPORT_PATH.with_suffix(".tmp.html")
        result.snapshot.save_html(str(tmp))
        tmp.replace(REPORT_PATH)
        RUNS.labels(status="ok").inc()
        self.last = {"status": "ok", "ts": datetime.now(UTC).isoformat(timespec="seconds"),
                     "window_rows": len(records), "window_from": records[0]["ts"], "window_to": records[-1]["ts"],
                     "drift_share": result.drift_share, "drifted_columns": result.drifted,
                     "dataset_drift": result.dataset_drift, "threshold": DRIFT_THRESHOLD,
                     "scores": {c: round(s, 4) for c, s in result.scores.items()}}
        return self.last

    def loop(self):
        while not self._stop.is_set():
            try:
                summary = self.run_once()
                if summary["status"] == "ok":
                    log.info("Дрейф: доля %.2f, сдвинулись %s", summary["drift_share"], summary["drifted_columns"])
            except Exception:
                RUNS.labels(status="error").inc()
                log.exception("Ошибка расчёта дрейфа")
            self._stop.wait(INTERVAL)

    def stop(self):
        self._stop.set()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.monitor = Monitor()
    log.info("Мониторинг: журнал %s, эталон %s (%d строк), окно %d, интервал %.0f с, колонки %s",
             LOG_PATH, REFERENCE_PATH, len(app.state.monitor.reference), WINDOW, INTERVAL, MONITORED)
    thread = threading.Thread(target=app.state.monitor.loop, daemon=True)
    thread.start()
    yield
    app.state.monitor.stop()


app = FastAPI(title="Taxi drift monitor", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/drift")
def drift():
    return JSONResponse(app.state.monitor.last)


@app.get("/report", response_class=HTMLResponse)
def report():
    if not REPORT_PATH.exists():
        return HTMLResponse("<p>Отчёта ещё нет: в журнале недостаточно запросов.</p>", status_code=404)
    return HTMLResponse(REPORT_PATH.read_text(encoding="utf-8"))

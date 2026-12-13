"""Сервис мониторинга сдвигов: журнал запросов API -> Evidently -> метрики Prometheus.

Раз в interval_sec читает из журнала запросов (общий том с API) последние window_size успешных прогнозов,
строит для них те же колонки, что и для эталона (src.drift.monitoring_frame), и сравнивает распределения
с эталонной выборкой (стадия DVC reference). Результат:
  GET /metrics  — метрики для Prometheus (доля сдвинувшихся колонок, расстояние по каждой колонке, ...);
  GET /drift    — последний результат в JSON;
  GET /report   — HTML-отчёт Evidently по последнему окну.

Качество модели (concept drift, ЛР8): прогнозы из журнала сопоставляются с фактическими ответами
(/feedback) по id поездки; recall, precision, F1 и PR-AUC считаются по последним perf_window размеченным
поездкам текущей модели. Эталон перечитывается, когда сервис переобучения выкладывает новый.

Запуск: uvicorn monitoring.drift_service:app --port 8001
"""
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest

from src.drift import DRIFT_THRESHOLD, MONITORED, compute_drift, monitoring_frame
from src.features import make_features
from src.journal import is_prediction, read_records
from src.retrain import classification_report, join_feedback
from src.utils import PROJECT_ROOT, load_params

log = logging.getLogger("uvicorn.error")
PARAMS = load_params()
CFG = PARAMS["monitoring"]
ANOMALY_SEC = PARAMS["target"]["anomaly_threshold_sec"]


def setting(name: str, default):
    return type(default)(os.environ.get(f"DRIFT_{name.upper()}", default))


LOG_PATH = Path(os.environ.get("REQUEST_LOG_PATH", PROJECT_ROOT / "logs" / "requests.jsonl"))
REFERENCE_PATH = Path(os.environ.get("REFERENCE_PATH", PROJECT_ROOT / CFG["reference_path"]))
REPORT_PATH = Path(os.environ.get("DRIFT_REPORT_PATH", PROJECT_ROOT / "monitoring" / "reports" / "drift_report.html"))
WINDOW = setting("window_size", int(CFG["window_size"]))
MIN_WINDOW = setting("min_window", int(CFG["min_window"]))
INTERVAL = setting("interval_sec", float(CFG["interval_sec"]))
PERF_WINDOW = setting("perf_window", int(CFG["perf_window"]))
PERF_MIN_POSITIVES = setting("perf_min_positives", int(CFG["perf_min_positives"]))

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
REFERENCE_ROWS = Gauge("drift_reference_rows", "Строк в эталоне")
REFERENCE_RELOADS = Counter("drift_reference_reloads_total", "Перезагрузки эталона после переобучения")
PERF = Gauge("model_performance", "Качество текущей модели на последних поездках с известным ответом", ["metric"])
PERF_ROWS = Gauge("model_performance_labeled_rows", "Размеченных поездок текущей модели в окне")
PERF_POSITIVES = Gauge("model_performance_positives", "Реальных аномалий среди них")
ACTUAL_RATE = Gauge("model_anomaly_rate", "Доля аномалий в окне размеченных поездок", ["kind"])
THRESHOLD.set(DRIFT_THRESHOLD)


# --- чтение журнала ------------------------------------------------------------------------------------

def read_window(path: Path, n: int) -> list[dict]:
    """Последние n успешных прогнозов из журнала."""
    return [r for r in read_records(path, max(n, PERF_WINDOW) * 6 + 2000) if is_prediction(r)][-n:]


def performance(records: list[dict], window: int, min_positives: int) -> dict:
    """Качество текущей модели (последней по журналу) на её последних window размеченных поездках."""
    labeled = join_feedback(records, ANOMALY_SEC)
    preds = [r for r in records if is_prediction(r)]
    if labeled.empty or not preds:
        return {"labeled": 0, "positives": 0}
    sha = preds[-1].get("model_sha256")
    df = labeled[labeled["model_sha256"] == sha].tail(window)
    if df.empty:
        return {"labeled": 0, "positives": 0, "model_sha256": sha}
    y = df["is_anomaly"].to_numpy()
    rep = classification_report(y, df["anomaly_probability"], 0.5)  # PR-AUC/ROC-AUC не зависят от порога
    pred = df["predicted_anomaly"].astype(int).to_numpy()            # решение модели с её собственным порогом
    tp = int(((pred == 1) & (y == 1)).sum())
    out = {"labeled": len(df), "positives": int(y.sum()), "model_sha256": sha,
           "actual_rate": float(y.mean()), "predicted_rate": float(pred.mean()),
           "recall": tp / max(int(y.sum()), 1), "precision": tp / max(int(pred.sum()), 1),
           "pr_auc": rep["pr_auc"], "roc_auc": rep["roc_auc"]}
    out["f1"] = 2 * out["precision"] * out["recall"] / max(out["precision"] + out["recall"], 1e-12)
    if out["positives"] < min_positives:   # на редком классе метрики по нескольким аномалиям — шум
        for k in ("recall", "precision", "f1", "pr_auc", "roc_auc"):
            out[k] = float("nan")
    return out


def window_frame(records: list[dict]) -> pd.DataFrame:
    raw = pd.DataFrame([r["input"] for r in records])
    raw["pickup_datetime"] = pd.to_datetime(raw["pickup_datetime"])
    return monitoring_frame(make_features(raw), [r["anomaly_probability"] for r in records])


# --- расчёт --------------------------------------------------------------------------------------------

class Monitor:
    def __init__(self):
        self._load_reference()
        self.last = {"status": "waiting", "detail": "расчёта ещё не было"}
        self.perf = {"labeled": 0, "positives": 0}
        self._stop = threading.Event()

    def _load_reference(self):
        self.reference = pd.read_parquet(REFERENCE_PATH)
        self.reference_mtime = REFERENCE_PATH.stat().st_mtime
        REFERENCE_ROWS.set(len(self.reference))
        PREDICTION_MEAN.labels(dataset="reference").set(self.reference["anomaly_probability"].mean())

    def _maybe_reload_reference(self):
        if REFERENCE_PATH.exists() and REFERENCE_PATH.stat().st_mtime != self.reference_mtime:
            self._load_reference()
            REFERENCE_RELOADS.inc()
            log.info("Эталон перезагружен: %d строк", len(self.reference))

    def update_performance(self, all_records: list[dict]) -> dict:
        self.perf = performance(all_records, PERF_WINDOW, PERF_MIN_POSITIVES)
        PERF_ROWS.set(self.perf["labeled"])
        PERF_POSITIVES.set(self.perf["positives"])
        for k in ("recall", "precision", "f1", "pr_auc", "roc_auc"):
            PERF.labels(metric=k).set(self.perf.get(k, float("nan")))
        for k in ("actual", "predicted"):
            ACTUAL_RATE.labels(kind=k).set(self.perf.get(f"{k}_rate", float("nan")))
        return self.perf

    def run_once(self) -> dict:
        self._maybe_reload_reference()
        all_records = read_records(LOG_PATH, max(WINDOW, PERF_WINDOW) * 6 + 2000)
        self.update_performance(all_records)
        records = [r for r in all_records if is_prediction(r)][-WINDOW:]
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


@app.get("/performance")
def performance_endpoint():
    perf = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in app.state.monitor.perf.items()}
    return JSONResponse(perf)


@app.get("/report", response_class=HTMLResponse)
def report():
    if not REPORT_PATH.exists():
        return HTMLResponse("<p>Отчёта ещё нет: в журнале недостаточно запросов.</p>", status_code=404)
    return HTMLResponse(REPORT_PATH.read_text(encoding="utf-8"))

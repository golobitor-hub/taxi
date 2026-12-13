"""Сервис непрерывного обучения: алерт мониторинга -> переобучение -> проверка -> выкатка модели.

Alertmanager присылает сработавшие алерты на POST /alerts. Если у алерта метка trigger_retrain="true"
(сдвиг данных или падение recall), сервис в фоне:
  1) берёт из журнала API свежие поездки с известным ответом (прогноз + /feedback);
  2) обучает challenger на них и на истории ct_base, подбирает порог (src/retrain.py);
  3) сравнивает с текущей моделью (champion) на самых свежих поездках;
  4) если challenger лучше — сохраняет новую версию, атомарно подменяет текущую модель и порог,
     строит новый эталон для монитора из последних запросов и вызывает POST /admin/reload у API;
  5) если challenger не лучше, но champion на свежих данных держит recall ≥ rebaseline_min_recall,
     сдвиг признаётся безвредным («новая норма»): модель остаётся, обновляется только эталон монитора.
Каждый запуск записывается в реестр registry.jsonl. После запуска действует пауза cooldown_sec.

Каталог RUNTIME_DIR (общий с API и монитором) при первом старте заполняется моделью, порогом и эталоном
из образа. Запуск: uvicorn ct.trainer_service:app --port 8002
"""
import json
import logging
import os
import shutil
import threading
import time
import urllib.request
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest

from src.drift import monitoring_frame
from src.features import make_features
from src.journal import is_prediction, read_records
from src.retrain import join_feedback, retrain
from src.utils import PROJECT_ROOT, load_params

log = logging.getLogger("uvicorn.error")
PARAMS = load_params()
CT = PARAMS["ct"]
ANOMALY_SEC = PARAMS["target"]["anomaly_threshold_sec"]

RUNTIME = Path(os.environ.get("RUNTIME_DIR", PROJECT_ROOT / "runtime"))
SEED = {  # откуда взять стартовые файлы, если в RUNTIME их ещё нет
    "final_model.joblib": PROJECT_ROOT / "models" / "final_model.joblib",
    "threshold.json": PROJECT_ROOT / "models" / "threshold.json",
    "reference.parquet": PROJECT_ROOT / PARAMS["monitoring"]["reference_path"],
}
BASE_PATH = Path(os.environ.get("CT_BASE_PATH", PROJECT_ROOT / CT["base_path"]))
LOG_PATH = Path(os.environ.get("REQUEST_LOG_PATH", PROJECT_ROOT / "logs" / "requests.jsonl"))
API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
COOLDOWN = float(os.environ.get("CT_COOLDOWN_SEC", CT["cooldown_sec"]))
RETRY = float(os.environ.get("CT_RETRY_SEC", CT["retry_sec"]))   # после отклонённой/пропущенной попытки
RECENT_MAX = int(CT["recent_max"])   # свежие данные — только последние поездки с ответом

RUNS = Counter("ct_retrain_runs_total", "Запуски переобучения", ["result"])
ALERTS = Counter("ct_alerts_received_total", "Алерты от Alertmanager", ["alertname", "status"])
VERSION = Gauge("ct_model_version", "Версия текущей модели")
BUSY = Gauge("ct_training_in_progress", "1, пока идёт переобучение")
LAST_RUN = Gauge("ct_last_retrain_timestamp_seconds", "Время окончания последнего переобучения")
DURATION = Gauge("ct_last_retrain_duration_seconds", "Длительность последнего переобучения")
SCORE = Gauge("ct_last_pr_auc", "PR-AUC на свежих данных при последнем переобучении", ["model"])


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def atomic_write(path: Path, write):
    """Запись через временный файл: API и монитор никогда не прочитают недописанный файл."""
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


class Trainer:
    def __init__(self):
        self.lock = threading.Lock()
        self.cooldown_until = 0.0
        self.registry = RUNTIME / "registry.jsonl"
        self.seed()
        self.version = self._last_version()
        VERSION.set(self.version)

    def seed(self):
        (RUNTIME / "models").mkdir(parents=True, exist_ok=True)
        for name, src in SEED.items():
            if not (RUNTIME / name).exists():
                shutil.copy2(src, RUNTIME / name)
                log.info("Стартовый файл: %s -> %s", src, RUNTIME / name)
        if not self.registry.exists():
            thr = json.loads((RUNTIME / "threshold.json").read_text(encoding="utf-8"))
            self._register({"ts": now(), "version": 1, "event": "initial", "promoted": True,
                            "detail": "модель из конвейера DVC (стадия train)", "threshold": thr["threshold"]})

    def _register(self, entry: dict):
        with open(self.registry, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def history(self) -> list[dict]:
        if not self.registry.exists():
            return []
        return [json.loads(x) for x in self.registry.read_text(encoding="utf-8").splitlines() if x.strip()]

    def _last_version(self) -> int:
        return max([e["version"] for e in self.history() if e.get("promoted")] or [1])

    # --- запуск ---------------------------------------------------------------------------------------
    def trigger(self, reason: str, force: bool = False) -> tuple[bool, str]:
        if self.lock.locked():
            return False, "переобучение уже идёт"
        left = self.cooldown_until - time.time()
        if left > 0 and not force:
            return False, f"пауза после прошлого запуска: ещё {left:.0f} с"
        threading.Thread(target=self.run, args=(reason,), daemon=True).start()
        return True, f"переобучение запущено: {reason}"

    def run(self, reason: str) -> dict:
        with self.lock:
            BUSY.set(1)
            t0 = time.time()
            entry = {"ts": now(), "event": "retrain", "reason": reason}
            try:
                entry |= self._retrain()
                RUNS.labels(result=entry["result"]).inc()
            except Exception as e:  # сервис не должен падать из-за ошибки обучения
                log.exception("Ошибка переобучения")
                entry |= {"result": "error", "promoted": False, "detail": repr(e)}
                RUNS.labels(result="error").inc()
            entry["duration_sec"] = round(time.time() - t0, 1)
            entry.setdefault("version", self.version)
            self._register(entry)
            DURATION.set(entry["duration_sec"])
            LAST_RUN.set(time.time())
            self.cooldown_until = time.time() + (COOLDOWN if entry["result"] in ("promoted", "rebaselined")
                                                 else RETRY)
            BUSY.set(0)
            log.info("Переобучение (%s): %s — %s", reason, entry["result"], entry.get("detail"))
            return entry

    def _retrain(self) -> dict:
        records = read_records(LOG_PATH, 400_000)
        recent = join_feedback(records, ANOMALY_SEC).tail(RECENT_MAX).reset_index(drop=True)
        champion = joblib.load(RUNTIME / "final_model.joblib")
        thr = json.loads((RUNTIME / "threshold.json").read_text(encoding="utf-8"))["threshold"]
        base = pd.read_parquet(BASE_PATH)
        res = retrain(base, recent, champion, thr, PARAMS)
        out = {"promoted": res.promoted, "detail": res.reason, "sizes": res.sizes,
               "champion": res.champion, "challenger": res.challenger}
        if res.champion:
            SCORE.labels(model="champion").set(res.champion["pr_auc"])
            SCORE.labels(model="challenger").set(res.challenger["pr_auc"])
        if not res.sizes.get("fit"):
            return out | {"result": "skipped"}
        if not res.promoted:
            if res.champion.get("recall", 0) >= CT["rebaseline_min_recall"]:
                ref_rows = self._new_reference(records, champion)
                return out | {"result": "rebaselined", "reference_rows": ref_rows,
                              "detail": out["detail"] + f"; champion держит recall {res.champion['recall']:.2f} — "
                                                       "эталон монитора обновлён, модель прежняя"}
            return out | {"result": "rejected"}

        version = self.version + 1
        joblib.dump(res.model, RUNTIME / "models" / f"model_v{version}.joblib")
        meta = {"threshold": res.threshold, "target_recall": PARAMS["threshold"]["target_recall"],
                "n_iter": int(res.model.n_iter_), "version": version, "trained_at": now(), "reason": out["detail"]}
        (RUNTIME / "models" / f"threshold_v{version}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        atomic_write(RUNTIME / "final_model.joblib", lambda p: joblib.dump(res.model, p))
        atomic_write(RUNTIME / "threshold.json", lambda p: p.write_text(json.dumps(meta, indent=2), encoding="utf-8"))
        ref_rows = self._new_reference(records, res.model)
        self.version = version
        VERSION.set(version)
        return out | {"result": "promoted", "version": version, "threshold": res.threshold,
                      "reference_rows": ref_rows, "api_reload": self._reload_api()}

    def _new_reference(self, records: list[dict], model) -> int:
        """Новый эталон монитора: последние входящие запросы с прогнозами новой модели."""
        preds = [r for r in records if is_prediction(r)][-CT["reference_size"]:]
        raw = pd.DataFrame([r["input"] for r in preds])
        raw["pickup_datetime"] = pd.to_datetime(raw["pickup_datetime"])
        X = make_features(raw, PARAMS["features"]["destination_known"])
        ref = monitoring_frame(X, model.predict_proba(X[model.feature_names_in_])[:, 1])
        atomic_write(RUNTIME / "reference.parquet", lambda p: ref.to_parquet(p, index=False))
        return len(ref)

    def _reload_api(self) -> dict:
        req = urllib.request.Request(API_URL + "/admin/reload", method="POST", data=b"",
                                     headers={"X-Admin-Token": os.environ.get("ADMIN_TOKEN", "")})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read())
        except Exception as e:
            return {"reloaded": False, "error": repr(e)}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.trainer = Trainer()
    log.info("Непрерывное обучение: каталог %s, версия модели %d, пауза %.0f с", RUNTIME, app.state.trainer.version,
             COOLDOWN)
    yield


app = FastAPI(title="Taxi continuous training", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/alerts")
async def alerts(request: Request):
    """Вебхук Alertmanager. Переобучение запускают только сработавшие алерты с trigger_retrain="true"."""
    payload = await request.json()
    trainer: Trainer = request.app.state.trainer
    reasons = []
    for a in payload.get("alerts", []):
        name, status = a.get("labels", {}).get("alertname", "?"), a.get("status", "?")
        ALERTS.labels(alertname=name, status=status).inc()
        if status == "firing" and a.get("labels", {}).get("trigger_retrain") == "true":
            reasons.append(name)
    if not reasons:
        return {"accepted": False, "detail": "нет алертов, запускающих переобучение"}
    accepted, detail = trainer.trigger("алерт " + ", ".join(sorted(set(reasons))))
    return {"accepted": accepted, "detail": detail}


@app.post("/retrain")
def retrain_now(request: Request, force: bool = False):
    accepted, detail = request.app.state.trainer.trigger("ручной запуск", force=force)
    return JSONResponse({"accepted": accepted, "detail": detail}, status_code=202 if accepted else 409)


@app.get("/status")
def status(request: Request):
    t: Trainer = request.app.state.trainer
    return {"version": t.version, "training": t.lock.locked(),
            "cooldown_left_sec": max(0, round(t.cooldown_until - time.time())), "history": t.history()[-10:]}

"""Стресс-тест контура CD4ML: испорченный поток -> алерты -> переобучение -> восстановление.

    docker compose up --build -d
    python scripts/stress_test.py                       # ~15 минут, протокол в reports/stress_test/

Источник поездок — holdout (последний период обучающих данных) с фактической длительностью: после каждого
прогноза скрипт отправляет ответ в /feedback, как это делала бы система учёта поездок.

Фазы:
  1. baseline — обычный поток. Ожидание: алертов нет, recall в норме.
  2. concept  — чистый concept drift при повышенной нагрузке: входы прежние, но поездки от CONCEPT_KM км идут
     в CONCEPT_FACTOR раза дольше (пробки); INVALID_SHARE запросов нарушают контракт данных.
     Ожидание: ModelRecallDegraded и HighValidationErrorRate; DataDriftDetected НЕ срабатывает (распределение
     входов не изменилось); алерт запускает переобучение, новая модель выкатывается. Фаза длится до выкатки.
  3. data     — к concept drift добавляется data drift: AIRPORT_SHARE поездок ночью едут в аэропорт JFK.
     Ожидание: DataDriftDetected; переобучение по этому алерту — выкатка новой модели или, если текущая
     модель справляется, обновление эталона («новая норма»). Фаза длится до реакции переобучения.
  4. recovery — тот же сдвиг без испорченных запросов. Ожидание: recall в норме, все алерты сняты,
     ошибок 5xx нет, время ответа p95 < 500 мс (по замерам клиента).
"""
import argparse
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ["id", "vendor_id", "pickup_datetime", "passenger_count", "pickup_longitude", "pickup_latitude",
          "dropoff_longitude", "dropoff_latitude", "store_and_fwd_flag"]
JFK = (-73.7781, 40.6413)
CONCEPT_KM, CONCEPT_FACTOR, AIRPORT_SHARE, INVALID_SHARE = 2.0, 3.0, 0.3, 0.08
TRIGGER_ALERTS = {"ModelRecallDegraded", "DataDriftDetected"}


def utc() -> str:
    return datetime.now(UTC).strftime("%H:%M:%S")


# --- данные --------------------------------------------------------------------------------------------

def load_pool(seed: int) -> pd.DataFrame:
    """Поездки holdout с ответами, кроме строк эталона монитора."""
    X = pd.read_parquet(ROOT / "data/features/X_holdout.parquet")
    meta = pd.read_parquet(ROOT / "data/features/meta_holdout.parquet")
    X = X.drop(X.sample(5000, random_state=42).index)          # те же строки, что в эталоне (src/reference.py)
    meta = meta.loc[X.index]
    df = pd.DataFrame({
        "id": meta["id"].to_numpy(), "vendor_id": X["vendor_id"].astype(int).to_numpy(),
        "pickup_datetime": meta["pickup_datetime"].to_numpy(),
        "passenger_count": X["passenger_count"].astype(int).to_numpy(),
        "pickup_longitude": X["pickup_longitude"].astype(float).to_numpy(),
        "pickup_latitude": X["pickup_latitude"].astype(float).to_numpy(),
        "dropoff_longitude": X["dropoff_longitude"].astype(float).to_numpy(),
        "dropoff_latitude": X["dropoff_latitude"].astype(float).to_numpy(),
        "store_and_fwd_flag": np.where(X["store_and_fwd_flag"].to_numpy() == 1, "Y", "N"),
        "trip_duration": meta["trip_duration"].astype(int).to_numpy(),
        "distance_km": X["distance_km"].astype(float).to_numpy()})
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def corrupt(df: pd.DataFrame, rng, airport_share: float) -> pd.DataFrame:
    df = df.copy()
    # data drift: часть поездок — ночью в аэропорт; их длительность считаем по скорости 25 км/ч
    airport = rng.random(len(df)) < airport_share
    hours = pd.to_timedelta(rng.integers(0, 6, airport.sum()), unit="h")
    df.loc[airport, "pickup_datetime"] = df.loc[airport, "pickup_datetime"].dt.normalize() + hours
    df.loc[airport, "dropoff_longitude"] = JFK[0] + rng.normal(0, 0.003, airport.sum())
    df.loc[airport, "dropoff_latitude"] = JFK[1] + rng.normal(0, 0.003, airport.sum())
    km = (np.abs(df["dropoff_latitude"] - df["pickup_latitude"]) * 111.19
          + np.abs(df["dropoff_longitude"] - df["pickup_longitude"]) * 111.19 * np.cos(np.radians(40.75)))
    df.loc[airport, "trip_duration"] = (km[airport] / 25 * 3600).astype(int)
    df["distance_km"] = km
    # concept drift: те же входы, но дальние поездки идут втрое дольше
    long = df["distance_km"] >= CONCEPT_KM
    df.loc[long, "trip_duration"] = np.minimum(df.loc[long, "trip_duration"] * CONCEPT_FACTOR, 86400).astype(int)
    return df


def spoil(trip: dict, rng) -> dict:
    k = rng.integers(0, 4)
    trip = dict(trip)
    if k == 0:
        trip["passenger_count"] = 0
    elif k == 1:
        trip["pickup_longitude"] = 0.0
    elif k == 2:
        trip["vendor_id"] = 9
    else:
        trip["trip_duration"] = 900
    return trip


# --- HTTP ------------------------------------------------------------------------------------------------

def http(method: str, url: str, body=None, timeout=10):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, None
    except Exception:
        return 0, None


class Traffic:
    def __init__(self, api: str):
        self.api = api
        self.codes, self.latency_ms, self.phase = {}, {}, "baseline"
        self.lock = threading.Lock()

    def one(self, trip: dict, duration: int, invalid: bool):
        t0 = time.perf_counter()
        code, _ = http("POST", self.api + "/predict", {k: v for k, v in trip.items() if k in FIELDS or invalid})
        ms = (time.perf_counter() - t0) * 1000
        with self.lock:
            self.codes[code] = self.codes.get(code, 0) + 1
            self.latency_ms.setdefault(self.phase, []).append(ms)
        if code == 200:
            http("POST", self.api + "/feedback", {"id": trip["id"], "trip_duration": int(duration)})

    def run(self, df: pd.DataFrame, rps: float, workers: int, invalid_share: float, rng, stop=lambda: False,
            max_seconds: float = 1e9):
        start = time.perf_counter()
        with ThreadPoolExecutor(workers) as pool:
            for i, row in enumerate(df.to_dict(orient="records")):
                if stop() or time.perf_counter() - start > max_seconds:
                    break
                trip = {k: row[k] for k in FIELDS}
                trip["pickup_datetime"] = pd.Timestamp(trip["pickup_datetime"]).strftime("%Y-%m-%dT%H:%M:%S")
                bad = rng.random() < invalid_share
                pool.submit(self.one, spoil(trip, rng) if bad else trip, row["trip_duration"], bad)
                delay = start + (i + 1) / rps - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
        return time.perf_counter() - start


# --- наблюдение ------------------------------------------------------------------------------------------

class Observer(threading.Thread):
    def __init__(self, prom: str, trainer: str, monitor: str):
        super().__init__(daemon=True)
        self.prom, self.trainer, self.monitor = prom, trainer, monitor
        self.samples, self.events, self.phase = [], [], "baseline"
        self.firing_since, self.version = {}, None
        self._stop = threading.Event()

    def q(self, expr: str):
        code, body = http("GET", self.prom + "/api/v1/query?" + urllib.parse.urlencode({"query": expr}))
        res = (body or {}).get("data", {}).get("result", [])
        return float(res[0]["value"][1]) if res else None

    def event(self, text: str):
        self.events.append({"time": utc(), "phase": self.phase, "event": text})
        print(f"  [{utc()}] {text}", flush=True)

    def sample(self):
        _, alerts = http("GET", self.prom + "/api/v1/alerts")
        active = {a["labels"]["alertname"]: a["state"] for a in (alerts or {}).get("data", {}).get("alerts", [])}
        firing = {n for n, s in active.items() if s == "firing"}
        for n in firing - set(self.firing_since):
            self.firing_since[n] = utc()
            self.event(f"алерт {n}: FIRING")
        for n in set(self.firing_since) - firing:
            self.event(f"алерт {n}: снят (сработал в {self.firing_since.pop(n)})")
        _, status = http("GET", self.trainer + "/status")
        version = (status or {}).get("version")
        if self.version is not None and version != self.version:
            self.event(f"модель: версия {self.version} -> {version}")
        self.version = version
        s = {"time": utc(), "phase": self.phase, "firing": sorted(firing),
             "pending": sorted(n for n, st in active.items() if st == "pending"),
             "recall": self.q('model_performance{metric="recall"}'),
             "precision": self.q('model_performance{metric="precision"}'),
             "pr_auc": self.q('model_performance{metric="pr_auc"}'),
             "actual_rate": self.q('model_anomaly_rate{kind="actual"}'),
             "drift_share": self.q("drift_share"), "model_version": version,
             "training": (status or {}).get("training"),
             "rps": self.q('sum(rate(api_requests_total{endpoint=~"/predict|/feedback"}[30s]))'),
             "p95_ms": self.p95_ms(),
             "errors_5xx": self.q('sum(api_requests_total{status=~"5.."}) or vector(0)')}
        self.samples.append(s)
        return s

    def p95_ms(self):
        v = self.q('histogram_quantile(0.95, sum by (le) '
                   '(rate(api_request_latency_seconds_bucket{endpoint="/predict"}[1m])))')
        return v * 1000 if v is not None else None

    def run(self):
        while not self._stop.is_set():
            try:
                self.sample()
            except Exception as e:
                print("  наблюдение:", e)
            self._stop.wait(5)

    def stop(self):
        self._stop.set()


# --- сценарий --------------------------------------------------------------------------------------------

def fmt(v, p=3):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.{p}f}" if isinstance(v, float) else v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--prom", default="http://127.0.0.1:9090")
    ap.add_argument("--trainer", default="http://127.0.0.1:8002")
    ap.add_argument("--monitor", default="http://127.0.0.1:8001")
    ap.add_argument("--baseline-sec", type=float, default=180)
    ap.add_argument("--phase-max-sec", type=float, default=480, help="предел фаз concept и data")
    ap.add_argument("--recovery-sec", type=float, default=240)
    ap.add_argument("--rps", type=float, default=25, help="поток в фазе baseline")
    ap.add_argument("--stress-rps", type=float, default=45, help="поток в остальных фазах")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "reports" / "stress_test"))
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    pool = load_pool(args.seed)
    n_base = int(args.baseline_sec * args.rps)
    n_phase = int(args.phase_max_sec * args.stress_rps)
    base_df = pool.iloc[:n_base]
    concept_df = corrupt(pool.iloc[n_base:n_base + n_phase].reset_index(drop=True), rng, airport_share=0.0)
    data_df = corrupt(pool.iloc[n_base + n_phase:].reset_index(drop=True), rng, airport_share=AIRPORT_SHARE)
    print(f"Поездок: baseline {len(base_df)} (аномалий {np.mean(base_df.trip_duration > 3600):.2%}), "
          f"concept {len(concept_df)} ({np.mean(concept_df.trip_duration > 3600):.2%}), "
          f"data {len(data_df)} ({np.mean(data_df.trip_duration > 3600):.2%})")

    def trainer_status():
        return http("GET", args.trainer + "/status")[1] or {}

    def retrains():
        return [h for h in trainer_status().get("history", []) if h.get("event") == "retrain"]

    start_version = trainer_status().get("version")
    obs = Observer(args.prom, args.trainer, args.monitor)
    obs.sample()
    obs.start()
    traffic = Traffic(args.api)
    timings = {"start": utc(), "start_version": start_version}
    phase_alerts = {}

    def set_phase(name, text):
        obs.phase = traffic.phase = name
        timings[name] = utc()
        obs.event(text)

    def fired_in(phase):
        return {e["event"].split()[1].rstrip(":") for e in obs.events if "FIRING" in e["event"] and e["phase"] == phase}

    print(f"[{utc()}] Фаза 1 — baseline: {args.rps} rps, {args.baseline_sec:.0f} с")
    traffic.run(base_df, args.rps, args.workers, 0.0, rng)

    set_phase("concept", "начало concept drift: те же входы, дальние поездки втрое дольше")
    print(f"[{utc()}] Фаза 2 — concept: {args.stress_rps} rps, {args.workers} потоков, до выкатки новой модели")
    n_before = len(retrains())
    v_concept = obs.version
    t = traffic.run(concept_df, args.stress_rps, args.workers, INVALID_SHARE, rng,
                    stop=lambda: obs.version is not None and v_concept is not None and obs.version > v_concept,
                    max_seconds=args.phase_max_sec)
    concept_runs = retrains()[n_before:]
    phase_alerts["concept"] = fired_in("concept")

    set_phase("data", "добавлен data drift: 30 % поездок ночью в аэропорт")
    print(f"[{utc()}] Фаза 3 — data: тот же concept drift + сдвиг входов, до реакции переобучения")
    n_before = len(retrains())

    def reacted():
        return any(h.get("result") in ("promoted", "rebaselined") and "DataDrift" in h.get("reason", "")
                   for h in retrains()[n_before:])
    checked = {"t": 0.0}

    def data_done():   # статус переобучения запрашиваем не чаще раза в 5 с
        if time.time() - checked["t"] < 5:
            return False
        checked["t"] = time.time()
        return reacted()
    t = traffic.run(data_df, args.stress_rps, args.workers, INVALID_SHARE, rng, stop=data_done,
                    max_seconds=args.phase_max_sec)
    used = int(t * args.stress_rps)
    data_runs = retrains()[n_before:]
    phase_alerts["data"] = fired_in("data")

    set_phase("recovery", "испорченные запросы прекращены, сдвиг продолжается")
    print(f"[{utc()}] Фаза 4 — recovery: тот же сдвиг без испорченных запросов, {args.recovery_sec:.0f} с")
    traffic.run(data_df.iloc[used:].reset_index(drop=True), args.stress_rps, args.workers, 0.0, rng,
                max_seconds=args.recovery_sec)
    time.sleep(10)
    obs.stop()
    final = obs.sample()
    timings["end"] = utc()

    history = retrains()
    baseline = [s for s in obs.samples if s["phase"] == "baseline"]
    recall_base = [s["recall"] for s in baseline if s["recall"] is not None and not np.isnan(s["recall"])]
    lat = {ph: {"n": len(v), "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)),
                "p99": float(np.percentile(v, 99)), "max": float(np.max(v))} for ph, v in traffic.latency_ms.items()}
    checks = [
        ("baseline: алерты не срабатывали", not any(s["firing"] for s in baseline)),
        ("baseline: recall в норме (≥ 0.7)", bool(recall_base) and min(recall_base) >= 0.7),
        ("concept: сработал алерт ModelRecallDegraded", "ModelRecallDegraded" in phase_alerts["concept"]),
        ("concept: DataDriftDetected не сработал (входы не менялись — Evidently concept drift не видит)",
         "DataDriftDetected" not in phase_alerts["concept"]),
        ("concept: сработал алерт HighValidationErrorRate", "HighValidationErrorRate" in phase_alerts["concept"]
         or "HighValidationErrorRate" in phase_alerts["data"]),
        ("concept: ModelRecallDegraded запустил переобучение, новая модель выкачена",
         any(h["result"] == "promoted" and "ModelRecallDegraded" in h["reason"] for h in concept_runs)),
        ("data: сработал алерт DataDriftDetected", "DataDriftDetected" in phase_alerts["data"]),
        ("data: DataDriftDetected запустил переобучение (выкатка или новая норма)",
         any(h["result"] in ("promoted", "rebaselined") and "DataDrift" in h["reason"] for h in data_runs)),
        ("каждая выкатка загружена в API без перезапуска",
         all(h.get("api_reload", {}).get("reloaded") for h in history if h["result"] == "promoted")),
        ("recovery: recall в норме (≥ 0.7)", final["recall"] is not None and final["recall"] >= 0.7),
        ("recovery: все алерты сняты", not final["firing"]),
        ("нагрузка: ошибок 5xx нет", (final["errors_5xx"] or 0) == 0 and 500 not in traffic.codes),
        ("нагрузка: p95 времени ответа < 500 мс в каждой фазе (замер клиента)",
         all(v["p95"] < 500 for v in lat.values())),
    ]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    settings = vars(args) | {"concept_km": CONCEPT_KM, "concept_factor": CONCEPT_FACTOR,
                             "airport_share": AIRPORT_SHARE, "invalid_share": INVALID_SHARE}
    report = {"timings": timings, "settings": settings, "http_codes": traffic.codes, "latency_ms": lat,
              "events": obs.events, "retrains": history, "checks": [{"check": c, "passed": bool(p)} for c, p in checks],
              "samples": obs.samples}
    (out / f"stress_test_{stamp}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str),
                                                   encoding="utf-8")
    lines = [f"# Стресс-тест контура CD4ML ({timings['start']}–{timings['end']} UTC)", "",
             f"Ответы API на /predict: {traffic.codes}", "", "## Проверки", ""]
    lines += [f"- [{'x' if p else ' '}] {c}" for c, p in checks]
    lines += ["", "## Время ответа /predict по замерам клиента, мс", "", "| фаза | запросов | p50 | p95 | p99 | max |",
              "|---|---|---|---|---|---|"]
    lines += [f"| {ph} | {v['n']} | {v['p50']:.0f} | {v['p95']:.0f} | {v['p99']:.0f} | {v['max']:.0f} |"
              for ph, v in lat.items()]
    lines += ["", "## События", ""] + [f"- {e['time']} ({e['phase']}): {e['event']}" for e in obs.events]
    lines += ["", "## Переобучения", ""]
    for h in history:
        ch, cl = h.get("champion", {}), h.get("challenger", {})
        lines.append(f"- {h['ts']}: {h['reason']} → **{h['result']}** ({h.get('duration_sec')} с): {h.get('detail')}; "
                     f"champion PR-AUC {fmt(ch.get('pr_auc'))}, recall {fmt(ch.get('recall'))}; "
                     f"challenger PR-AUC {fmt(cl.get('pr_auc'))}, recall {fmt(cl.get('recall'))}, "
                     f"порог {fmt(cl.get('threshold'))}; данные {h.get('sizes')}")
    lines += ["", "## Состояние по времени (каждые ~30 с)", "",
              "| время | фаза | recall | precision | доля аномалий | доля сдвига | версия | алерты |",
              "|---|---|---|---|---|---|---|---|"]
    for s in obs.samples[::6] + [final]:
        lines.append(f"| {s['time']} | {s['phase']} | {fmt(s['recall'], 2)} | {fmt(s['precision'], 2)} | "
                     f"{fmt(s['actual_rate'], 3)} | {fmt(s['drift_share'], 2)} | {s['model_version']} | "
                     f"{', '.join(s['firing']) or '—'} |")
    md = out / f"stress_test_{stamp}.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(["", "Проверки:"] + [f"  [{'OK' if p else '!!'}] {c}" for c, p in checks]))
    print(f"Протокол: {md}")
    raise SystemExit(0 if all(p for _, p in checks) else 1)


if __name__ == "__main__":
    main()

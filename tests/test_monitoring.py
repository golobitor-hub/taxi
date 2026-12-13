"""Тесты ЛР7: журнал запросов и метрики API, расчёт сдвигов (src/drift.py), сервис мониторинга."""
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import EXAMPLE_TRIP
from monitoring import drift_service
from src.drift import CATEGORICAL, MONITORED, NUMERICAL, compute_drift, monitoring_frame
from src.features import make_features

# --- журнал запросов и метрики API -------------------------------------------------------------------


@pytest.fixture
def api(model_files, tmp_path, monkeypatch):
    model_path, thr_path, _ = model_files
    log = tmp_path / "requests.jsonl"
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("THRESHOLD_PATH", str(thr_path))
    monkeypatch.setenv("REQUEST_LOG_PATH", str(log))
    with TestClient(app) as c:
        yield c, log


def read_log(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def metric(client, name: str, **labels) -> float:
    """Значение метрики из /metrics (0, если такой серии ещё нет)."""
    want = ",".join(f'{k}="{v}"' for k, v in sorted(labels.items()))
    for line in client.get("/metrics").text.splitlines():
        if line.startswith(name + "{") or line.startswith(name + " "):
            series, value = line.rsplit(" ", 1)
            got = series[len(name):].strip("{}")
            if ",".join(sorted(got.split(","))) == want or (not labels and not got):
                return float(value)
    return 0.0


def test_prediction_is_logged(api):
    client, log = api
    r = client.post("/predict", json=EXAMPLE_TRIP, headers={"X-Request-ID": "test-123"})
    assert r.headers["X-Request-ID"] == "test-123"
    rec = read_log(log)[-1]
    assert rec["request_id"] == "test-123" and rec["status"] == 200 and rec["endpoint"] == "/predict"
    assert rec["input"] == EXAMPLE_TRIP
    assert rec["anomaly_probability"] == r.json()["anomaly_probability"]
    assert rec["is_anomaly"] == r.json()["is_anomaly"]
    assert len(rec["model_sha256"]) == 12 and rec["latency_ms"] >= 0


def test_batch_logs_one_line_per_trip(api):
    client, log = api
    trips = [{**EXAMPLE_TRIP, "id": f"t{i}"} for i in range(3)]
    client.post("/predict/batch", json={"trips": trips})
    recs = read_log(log)[-3:]
    assert [r["input"]["id"] for r in recs] == ["t0", "t1", "t2"]
    assert len({r["request_id"] for r in recs}) == 1      # один запрос — один request_id


def test_rejected_request_is_logged(api):
    client, log = api
    client.post("/predict", json={**EXAMPLE_TRIP, "passenger_count": 9, "trip_duration": 900})
    rec = read_log(log)[-1]
    assert rec["status"] == 422 and "input" not in rec
    assert {(e["field"], e["type"]) for e in rec["errors"]} == {
        ("passenger_count", "less_than_equal"), ("trip_duration", "extra_forbidden")}


def test_metrics_endpoint_counts(api):
    client, _ = api
    before = metric(client, "api_validation_errors_total", field="vendor_id", error_type="literal_error")
    n_before = sum(metric(client, "api_predictions_total", result=r) for r in ("normal", "anomaly"))
    client.post("/predict", json=EXAMPLE_TRIP)
    client.post("/predict", json={**EXAMPLE_TRIP, "vendor_id": 7})
    assert metric(client, "api_validation_errors_total", field="vendor_id", error_type="literal_error") == before + 1
    assert sum(metric(client, "api_predictions_total", result=r) for r in ("normal", "anomaly")) == n_before + 1
    assert metric(client, "api_requests_total", endpoint="/predict", method="POST", status="422") >= 1
    assert "api_request_latency_seconds_bucket" in client.get("/metrics").text


def test_unknown_paths_do_not_create_new_series(api):
    client, _ = api
    client.get("/random/path/123")
    text = client.get("/metrics").text
    assert "/random/path/123" not in text and 'endpoint="other"' in text


# --- расчёт сдвигов ------------------------------------------------------------------------------------


@pytest.fixture
def reference(raw_sample):
    rng = np.random.default_rng(0)
    return monitoring_frame(make_features(raw_sample), rng.uniform(0, 1, len(raw_sample)))


def test_monitoring_frame_columns(reference):
    assert list(reference.columns) == MONITORED
    assert all(reference[c].dtype == "float64" for c in NUMERICAL)
    assert all(reference[c].dtype == "int64" for c in CATEGORICAL)


def test_no_drift_on_identical_data(reference):
    result = compute_drift(reference, reference.copy())
    assert result.drift_share == 0 and not result.dataset_drift and result.drifted == []
    assert set(result.scores) == set(MONITORED)
    assert max(result.scores.values()) < 1e-9


def test_numerical_shift_detected_only_in_that_column(reference):
    current = reference.assign(passenger_count=reference["passenger_count"] + 3)
    result = compute_drift(reference, current)
    assert result.drifted == ["passenger_count"]
    assert result.methods["passenger_count"] == "wasserstein"
    assert result.drift_share == pytest.approx(1 / len(MONITORED))


def test_categorical_shift_detected(reference):
    current = reference.assign(vendor_id=1)
    result = compute_drift(reference, current)
    assert "vendor_id" in result.drifted and result.methods["vendor_id"] == "jensenshannon"


def test_dataset_drift_when_most_columns_shift(reference):
    current = reference.copy()
    for c in NUMERICAL:
        current[c] = current[c] + current[c].std() * 3
    result = compute_drift(reference, current)
    assert result.drift_share >= 0.5 and result.dataset_drift


# --- сервис мониторинга --------------------------------------------------------------------------------


def write_log(path, raw: pd.DataFrame, tail_lines=()):
    with open(path, "w", encoding="utf-8") as f:
        for i, row in enumerate(raw.to_dict(orient="records")):
            trip = {k: row[k] for k in EXAMPLE_TRIP if k != "id"} | {"id": f"t{i}"}
            trip["pickup_datetime"] = pd.Timestamp(trip["pickup_datetime"]).isoformat()
            f.write(json.dumps({"ts": f"2026-01-01T00:00:{i % 60:02d}", "status": 200, "input": trip,
                                "anomaly_probability": 0.2, "is_anomaly": False}) + "\n")
        for line in tail_lines:  # в конце журнала: именно их монитор встретит в окне последних строк
            f.write(line + "\n")


def test_read_window_skips_rejected_and_broken_lines(tmp_path, raw_sample):
    log = tmp_path / "requests.jsonl"
    write_log(log, raw_sample.head(30), tail_lines=['{"status": 422, "errors": []}', '{"обрезанная строка'])
    rows = drift_service.read_window(log, 20)
    assert len(rows) == 20 and all(r["status"] == 200 for r in rows)
    assert rows[-1]["input"]["id"] == "t29"                          # последние строки журнала


def test_read_window_includes_rotated_files(tmp_path, raw_sample):
    log = tmp_path / "requests.jsonl"
    write_log(tmp_path / "requests.jsonl.1", raw_sample.head(10))     # более старая часть журнала
    write_log(log, raw_sample.iloc[10:15])
    assert len(drift_service.read_window(log, 100)) == 15


def test_window_frame_matches_reference_columns(tmp_path, raw_sample):
    log = tmp_path / "requests.jsonl"
    write_log(log, raw_sample.head(50))
    frame = drift_service.window_frame(drift_service.read_window(log, 50))
    assert list(frame.columns) == MONITORED and len(frame) == 50


@pytest.mark.filterwarnings("ignore:invalid value encountered in divide:RuntimeWarning")
def test_monitor_run_once(tmp_path, raw_sample, reference, monkeypatch):
    log, ref_path, report = tmp_path / "requests.jsonl", tmp_path / "ref.parquet", tmp_path / "report.html"
    reference.to_parquet(ref_path)
    monkeypatch.setattr(drift_service, "LOG_PATH", log)
    monkeypatch.setattr(drift_service, "REFERENCE_PATH", ref_path)
    monkeypatch.setattr(drift_service, "REPORT_PATH", report)
    monkeypatch.setattr(drift_service, "MIN_WINDOW", 100)
    monkeypatch.setattr(drift_service, "WINDOW", 300)

    write_log(log, raw_sample.head(50))
    monitor = drift_service.Monitor()
    assert monitor.run_once()["status"] == "waiting" and not report.exists()

    write_log(log, raw_sample.assign(passenger_count=6))             # все поездки — по 6 пассажиров
    summary = monitor.run_once()
    assert summary["status"] == "ok" and summary["window_rows"] == 300
    assert "passenger_count" in summary["drifted_columns"]
    assert report.exists() and "<html" in report.read_text(encoding="utf-8").lower()
    text = drift_service.generate_latest().decode()
    assert 'drift_column_drifted{column="passenger_count"} 1.0' in text

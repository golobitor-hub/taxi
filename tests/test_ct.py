"""Тесты ЛР8: обратная связь, качество модели в мониторе, переобучение (src/retrain.py) и его сервис."""
import copy
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import EXAMPLE_TRIP
from ct import trainer_service
from monitoring import drift_service
from src.features import make_features
from src.retrain import classification_report, join_feedback, retrain
from src.utils import load_params

FIELDS = ["id", "vendor_id", "pickup_datetime", "passenger_count", "pickup_longitude", "pickup_latitude",
          "dropoff_longitude", "dropoff_latitude", "store_and_fwd_flag"]


def prediction(trip_id, proba, is_anomaly, sha="aaa", ts="2026-01-01T00:00:00"):
    return {"ts": ts, "status": 200, "input": {**EXAMPLE_TRIP, "id": trip_id}, "anomaly_probability": proba,
            "is_anomaly": is_anomaly, "model_sha256": sha}


def feedback(trip_id, duration):
    return {"type": "feedback", "id": trip_id, "trip_duration": duration}


# --- сопоставление прогнозов и ответов ----------------------------------------------------------------

def test_join_feedback_matches_by_id():
    recs = [prediction("a", 0.9, True), prediction("b", 0.1, False), prediction("c", 0.2, False),
            {"status": 422, "errors": []}, feedback("a", 5000), feedback("b", 300), feedback("x", 100)]
    df = join_feedback(recs, 3600)
    assert list(df["id"]) == ["a", "b"]                                 # «c» без ответа, «x» без прогноза
    assert list(df["is_anomaly"]) == [1, 0] and list(df["predicted_anomaly"]) == [True, False]


def test_join_feedback_last_answer_wins():
    df = join_feedback([prediction("a", 0.5, True), feedback("a", 100), feedback("a", 7000)], 3600)
    assert df["trip_duration"].item() == 7000 and df["is_anomaly"].item() == 1


def test_classification_report_single_class_is_nan():
    rep = classification_report([0, 0, 0], [0.1, 0.2, 0.3], 0.5)
    assert np.isnan(rep["pr_auc"]) and rep["positives"] == 0


# --- качество модели в мониторе ------------------------------------------------------------------------

def test_performance_only_current_model():
    old = [prediction(f"o{i}", 0.9, True, sha="old") for i in range(30)]
    new = [prediction(f"n{i}", 0.9 if i < 15 else 0.1, i < 15, sha="new") for i in range(30)]
    fb = [feedback(f"o{i}", 5000) for i in range(30)] + [feedback(f"n{i}", 5000) for i in range(30)]
    perf = drift_service.performance(old + new + fb, window=1000, min_positives=20)
    assert perf["model_sha256"] == "new" and perf["labeled"] == 30
    assert perf["recall"] == pytest.approx(0.5) and perf["precision"] == pytest.approx(1.0)


def test_performance_hidden_when_few_positives():
    recs = [prediction(f"t{i}", 0.1, False) for i in range(50)] + [feedback(f"t{i}", 300 if i else 5000)
                                                                   for i in range(50)]
    perf = drift_service.performance(recs, window=1000, min_positives=20)
    assert perf["labeled"] == 50 and perf["positives"] == 1 and np.isnan(perf["recall"])


# --- переобучение ---------------------------------------------------------------------------------------

@pytest.fixture
def ct_params():
    p = copy.deepcopy(load_params())
    p["ct"].update(min_labeled=200, min_positives=20, recent_weight=10, min_gain=0.02)
    p["model"].update(max_iter=60)
    return p


def concept_trips(raw_sample, n=1200, seed=0):
    """Новая закономерность: аномальны все поездки до полудня (старая модель о ней не знает)."""
    rng = np.random.default_rng(seed)
    df = raw_sample.sample(n, replace=True, random_state=seed).reset_index(drop=True)
    hours = rng.integers(0, 24, n)
    df["pickup_datetime"] = pd.Timestamp("2016-06-01") + pd.to_timedelta(np.arange(n) * 60, unit="s")
    df["pickup_datetime"] = df["pickup_datetime"].dt.normalize() + pd.to_timedelta(hours, unit="h")
    df["id"] = [f"c{i}" for i in range(n)]
    df["trip_duration"] = np.where(hours < 12, 5000, 300)
    df["is_anomaly"] = (df["trip_duration"] > 3600).astype("int8")
    return df


@pytest.fixture
def base(raw_sample):
    X = make_features(raw_sample)
    X["is_anomaly"] = (raw_sample["trip_duration"] > 3600).astype("int8").to_numpy()
    return X


def test_retrain_skips_without_enough_labels(base, model_files, ct_params, raw_sample):
    _, _, champion = model_files
    res = retrain(base, concept_trips(raw_sample, n=100), champion, 0.5, ct_params)
    assert not res.promoted and "мало свежих" in res.reason and res.model is None


def test_retrain_promotes_better_challenger(base, model_files, ct_params, raw_sample):
    _, _, champion = model_files
    res = retrain(base, concept_trips(raw_sample), champion, 0.5, ct_params)
    assert res.promoted, res.reason
    assert res.challenger["pr_auc"] > res.champion["pr_auc"] + 0.2
    assert res.challenger["recall"] >= 0.8
    assert res.sizes["fit"] + res.sizes["calib"] + res.sizes["test"] == res.sizes["recent"]
    assert list(res.model.feature_names_in_) == list(champion.feature_names_in_)


def test_retrain_rejects_when_gain_too_small(base, model_files, ct_params, raw_sample):
    _, _, champion = model_files
    ct_params["ct"]["min_gain"] = 2.0          # недостижимый прирост PR-AUC
    res = retrain(base, concept_trips(raw_sample), champion, 0.5, ct_params)
    assert not res.promoted and "не лучше" in res.reason and res.challenger


# --- сервис переобучения ---------------------------------------------------------------------------------

@pytest.fixture
def trainer_env(tmp_path, model_files, monkeypatch, base, raw_sample, ct_params):
    model_path, thr_path, _ = model_files
    ref = tmp_path / "ref.parquet"
    from src.drift import monitoring_frame
    monitoring_frame(make_features(raw_sample), np.full(len(raw_sample), 0.2)).to_parquet(ref)
    base_path = tmp_path / "base.parquet"
    base.to_parquet(base_path)
    runtime, log = tmp_path / "runtime", tmp_path / "requests.jsonl"
    monkeypatch.setattr(trainer_service, "RUNTIME", runtime)
    monkeypatch.setattr(trainer_service, "SEED", {"final_model.joblib": model_path, "threshold.json": thr_path,
                                                  "reference.parquet": ref})
    monkeypatch.setattr(trainer_service, "BASE_PATH", base_path)
    monkeypatch.setattr(trainer_service, "LOG_PATH", log)
    monkeypatch.setattr(trainer_service, "PARAMS", ct_params)
    monkeypatch.setattr(trainer_service, "API_URL", "http://127.0.0.1:9")   # API нет — перезагрузка не удастся
    return runtime, log


def write_journal(log, trips: pd.DataFrame, champion):
    X = make_features(trips)[champion.feature_names_in_]
    proba = champion.predict_proba(X)[:, 1]
    with open(log, "w", encoding="utf-8") as f:
        for row, p in zip(trips.to_dict(orient="records"), proba, strict=True):
            inp = {k: row[k] for k in FIELDS} | {"pickup_datetime": pd.Timestamp(row["pickup_datetime"]).isoformat()}
            f.write(json.dumps({"ts": "t", "status": 200, "input": inp, "anomaly_probability": float(p),
                                "is_anomaly": bool(p >= 0.5), "model_sha256": "x"}) + "\n")
            f.write(json.dumps({"type": "feedback", "id": row["id"],
                                "trip_duration": int(row["trip_duration"])}) + "\n")


def test_trainer_seeds_runtime(trainer_env):
    runtime, _ = trainer_env
    t = trainer_service.Trainer()
    assert {p.name for p in runtime.iterdir()} >= {"final_model.joblib", "threshold.json", "reference.parquet",
                                                   "registry.jsonl", "models"}
    assert t.version == 1 and t.history()[0]["event"] == "initial"


def test_trainer_skips_without_data(trainer_env):
    runtime, log = trainer_env
    log.write_text("", encoding="utf-8")
    entry = trainer_service.Trainer().run("тест")
    assert entry["result"] == "skipped" and entry["version"] == 1
    assert json.loads((runtime / "registry.jsonl").read_text(encoding="utf-8").splitlines()[-1])["result"] == "skipped"


def test_trainer_promotes_and_swaps_model(trainer_env, model_files, raw_sample):
    runtime, log = trainer_env
    _, _, champion = model_files
    write_journal(log, concept_trips(raw_sample), champion)
    t = trainer_service.Trainer()
    old_ref = pd.read_parquet(runtime / "reference.parquet")
    entry = t.run("алерт ModelRecallDegraded")
    assert entry["result"] == "promoted", entry["detail"]
    assert entry["version"] == 2 and t.version == 2
    assert (runtime / "models" / "model_v2.joblib").exists()
    meta = json.loads((runtime / "threshold.json").read_text(encoding="utf-8"))
    assert meta["version"] == 2 and meta["threshold"] == pytest.approx(entry["threshold"])
    model_path, _, _ = model_files
    assert (runtime / "final_model.joblib").read_bytes() != model_path.read_bytes()   # файл модели подменён
    new_model = joblib.load(runtime / "final_model.joblib")
    X = make_features(raw_sample)[champion.feature_names_in_]
    assert not np.allclose(new_model.predict_proba(X)[:, 1], champion.predict_proba(X)[:, 1])
    assert not pd.read_parquet(runtime / "reference.parquet").equals(old_ref)      # эталон обновлён
    assert entry["api_reload"]["reloaded"] is False                                 # API в тесте нет
    assert t.cooldown_until > 0


def test_alert_webhook_triggers_only_marked_alerts(trainer_env, monkeypatch):
    calls = []
    monkeypatch.setattr(trainer_service.Trainer, "trigger", lambda self, reason, force=False: (calls.append(reason)
                                                                                                or (True, "ok")))
    with TestClient(trainer_service.app) as c:
        r = c.post("/alerts", json={"alerts": [{"status": "firing", "labels": {"alertname": "HighLatencyP95"}}]})
        assert r.json()["accepted"] is False and not calls
        r = c.post("/alerts", json={"alerts": [
            {"status": "resolved", "labels": {"alertname": "DataDriftDetected", "trigger_retrain": "true"}},
            {"status": "firing", "labels": {"alertname": "ModelRecallDegraded", "trigger_retrain": "true"}}]})
        assert r.json()["accepted"] is True and calls == ["алерт ModelRecallDegraded"]
        assert 'ct_alerts_received_total{alertname="HighLatencyP95",status="firing"} 1.0' in c.get("/metrics").text


def test_trigger_respects_cooldown(trainer_env):
    t = trainer_service.Trainer()
    t.cooldown_until = trainer_service.time.time() + 100
    accepted, detail = t.trigger("алерт")
    assert not accepted and "пауза" in detail


# --- API: обратная связь и перезагрузка модели ------------------------------------------------------------

@pytest.fixture
def api(model_files, tmp_path, monkeypatch):
    model_path, thr_path, _ = model_files
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("THRESHOLD_PATH", str(thr_path))
    monkeypatch.setenv("REQUEST_LOG_PATH", str(tmp_path / "requests.jsonl"))
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    with TestClient(app) as c:
        yield c, tmp_path / "requests.jsonl"


def test_feedback_is_logged(api):
    client, log = api
    r = client.post("/feedback", json={"id": "t1", "trip_duration": 7200})
    assert r.status_code == 200 and r.json() == {"accepted": True, "is_anomaly": True}
    rec = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["type"] == "feedback" and rec["id"] == "t1" and rec["trip_duration"] == 7200


@pytest.mark.parametrize("body", [{"id": "t1", "trip_duration": 0}, {"id": "", "trip_duration": 10},
                                  {"trip_duration": 10}, {"id": "t1", "trip_duration": 10, "extra": 1}])
def test_feedback_validation(api, body):
    assert api[0].post("/feedback", json=body).status_code == 422


def test_admin_reload_requires_token(api):
    client, _ = api
    assert client.post("/admin/reload").status_code == 403
    assert client.post("/admin/reload", headers={"X-Admin-Token": "wrong"}).status_code == 403


def test_admin_reload_swaps_model(api, model_files, tmp_path, monkeypatch, raw_sample):
    client, _ = api
    from sklearn.ensemble import HistGradientBoostingClassifier
    X = make_features(raw_sample)
    other = HistGradientBoostingClassifier(max_iter=5, random_state=1).fit(X, (X["pickup_hour"] < 12).astype(int))
    joblib.dump(other, tmp_path / "other.joblib")
    before = client.get("/model/info").json()["model_sha256"]
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "other.joblib"))
    r = client.post("/admin/reload", headers={"X-Admin-Token": "secret"})
    assert r.status_code == 200 and r.json()["previous_sha256"] == before
    assert client.get("/model/info").json()["model_sha256"] == r.json()["model_sha256"] != before
    assert client.post("/predict", json=EXAMPLE_TRIP).status_code == 200


def test_admin_reload_keeps_old_model_on_error(api, tmp_path, monkeypatch):
    client, _ = api
    before = client.get("/model/info").json()["model_sha256"]
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    assert client.post("/admin/reload", headers={"X-Admin-Token": "secret"}).status_code == 500
    assert client.get("/model/info").json()["model_sha256"] == before


def test_trainer_rebaselines_when_champion_is_fine(trainer_env, model_files, raw_sample):
    """Повторный запуск на тех же данных: модель уже хорошая — сдвиг безвреден, обновляется только эталон."""
    runtime, log = trainer_env
    _, _, champion = model_files
    write_journal(log, concept_trips(raw_sample), champion)
    t = trainer_service.Trainer()
    assert t.run("алерт ModelRecallDegraded")["result"] == "promoted"
    model_bytes = (runtime / "final_model.joblib").read_bytes()
    (runtime / "reference.parquet").unlink()
    entry = t.run("алерт DataDriftDetected")
    assert entry["result"] == "rebaselined", entry["detail"]
    assert entry["champion"]["recall"] >= 0.8 and t.version == 2
    assert (runtime / "final_model.joblib").read_bytes() == model_bytes        # модель прежняя
    assert (runtime / "reference.parquet").exists()                            # эталон построен заново

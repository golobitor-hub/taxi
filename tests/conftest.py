"""Общие фикстуры тестов.

tests/fixtures/train_sample.csv — 400 реальных строк из data/raw/train.csv (random_state=42).
Полный датасет в CI недоступен (лежит в DVC-хранилище), поэтому тесты данных в CI идут на этой
выборке, а тесты с маркером `data` запускаются на полном датасете только локально.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from src.features import make_features
from src.utils import PROJECT_ROOT, load_params

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def params() -> dict:
    return load_params(PROJECT_ROOT / "params.yaml")


@pytest.fixture(scope="session")
def vcfg(params) -> dict:
    return params["validation"]


@pytest.fixture
def raw_sample() -> pd.DataFrame:
    return pd.read_csv(FIXTURES / "train_sample.csv", parse_dates=["pickup_datetime", "dropoff_datetime"])


def make_trip(**overrides) -> dict:
    """Одна корректная поездка по Манхэттену; поля можно переопределить."""
    row = {
        "id": "id0000001", "vendor_id": 1,
        "pickup_datetime": pd.Timestamp("2016-03-14 08:30:00"),
        "dropoff_datetime": pd.Timestamp("2016-03-14 08:45:00"),
        "passenger_count": 1,
        "pickup_longitude": -73.98, "pickup_latitude": 40.75,
        "dropoff_longitude": -73.96, "dropoff_latitude": 40.77,
        "store_and_fwd_flag": "N", "trip_duration": 900,
    }
    row.update(overrides)
    return row


@pytest.fixture
def trips():
    """Фабрика DataFrame из списка переопределений: trips({}, {"passenger_count": 9}, ...)."""
    def _make(*rows: dict) -> pd.DataFrame:
        return pd.DataFrame([make_trip(id=f"id{i:07d}", **r) for i, r in enumerate(rows)])
    return _make


TEST_THRESHOLD = 0.5


@pytest.fixture(scope="session")
def model_files(tmp_path_factory):
    """Маленькая модель того же типа, что и настоящая (та хранится в DVC и в CI недоступна)."""
    sample = pd.read_csv(FIXTURES / "train_sample.csv", parse_dates=["pickup_datetime", "dropoff_datetime"])
    X = make_features(sample)
    y = (sample["trip_duration"] > sample["trip_duration"].median()).astype(int)  # сбалансированная цель
    model = HistGradientBoostingClassifier(max_iter=20, random_state=0).fit(X, y)
    d = tmp_path_factory.mktemp("model")
    joblib.dump(model, d / "model.joblib")
    (d / "threshold.json").write_text(json.dumps({"threshold": TEST_THRESHOLD, "target_recall": 0.9, "n_iter": 20}))
    return d / "model.joblib", d / "threshold.json", model

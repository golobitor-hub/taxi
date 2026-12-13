"""Расчёт сдвига распределений (data drift) входных данных и прогнозов модели с помощью Evidently.

Одни и те же функции используют стадия DVC `reference` (эталонная выборка) и сервис мониторинга
(monitoring/drift_service.py), поэтому эталон и текущие запросы описываются одинаково.

Методы заданы явно: для числовых колонок — расстояние Вассерштейна, нормированное на стандартное
отклонение эталона (0 — распределения совпадают; 0.1 — сдвиг на десятую часть «типичного разброса»;
может быть больше 1), для категориальных — расстояние Йенсена–Шеннона (от 0 до 1). Колонка считается
сдвинувшейся при расстоянии ≥ DRIFT_THRESHOLD.
Без явного выбора Evidently на малых выборках (≤ 1000 строк) переходит на p-value тестов, и смысл
метрики в дашборде менялся бы в зависимости от размера окна.
"""
from dataclasses import dataclass

import pandas as pd

NUMERICAL = ["passenger_count", "pickup_hour", "pickup_longitude", "pickup_latitude",
             "dropoff_longitude", "dropoff_latitude", "distance_km", "anomaly_probability"]
CATEGORICAL = ["vendor_id", "store_and_fwd_flag", "pickup_dow", "is_weekend"]
MONITORED = NUMERICAL + CATEGORICAL

NUM_METHOD = "wasserstein"
CAT_METHOD = "jensenshannon"
DRIFT_THRESHOLD = 0.1       # расстояние, начиная с которого колонка считается сдвинувшейся
DATASET_DRIFT_SHARE = 0.5   # доля сдвинувшихся колонок, начиная с которой сдвинулся весь набор


def monitoring_frame(features: pd.DataFrame, anomaly_probability) -> pd.DataFrame:
    """Колонки для мониторинга из признаков make_features и вероятности аномалии модели."""
    out = features[[c for c in MONITORED if c != "anomaly_probability"]].copy()
    out["anomaly_probability"] = list(anomaly_probability)
    for c in CATEGORICAL:
        out[c] = out[c].astype("int64")
    for c in NUMERICAL:
        out[c] = out[c].astype("float64")
    return out[MONITORED].reset_index(drop=True)


@dataclass
class DriftResult:
    drift_share: float              # доля сдвинувшихся колонок
    drifted_columns: int
    dataset_drift: bool             # drift_share >= DATASET_DRIFT_SHARE
    scores: dict                    # колонка -> расстояние
    methods: dict                   # колонка -> метод
    snapshot: object                # результат Evidently (для HTML-отчёта)

    @property
    def drifted(self) -> list:
        return [c for c, s in self.scores.items() if s >= DRIFT_THRESHOLD]


def compute_drift(reference: pd.DataFrame, current: pd.DataFrame) -> DriftResult:
    from evidently import DataDefinition, Dataset, Report  # тяжёлый импорт — только когда нужен
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(numerical_columns=NUMERICAL, categorical_columns=CATEGORICAL)
    preset = DataDriftPreset(columns=MONITORED, num_method=NUM_METHOD, cat_method=CAT_METHOD,
                             threshold=DRIFT_THRESHOLD, drift_share=DATASET_DRIFT_SHARE)
    snapshot = Report([preset]).run(
        current_data=Dataset.from_pandas(current[MONITORED], data_definition=definition),
        reference_data=Dataset.from_pandas(reference[MONITORED], data_definition=definition),
    )
    scores, methods, share, count = {}, {}, 0.0, 0
    for m in snapshot.dict()["metrics"]:
        cfg = m["config"]
        if cfg["type"].endswith("DriftedColumnsCount"):
            share, count = float(m["value"]["share"]), int(m["value"]["count"])
        elif cfg["type"].endswith("ValueDrift"):
            scores[cfg["column"]] = float(m["value"])
            methods[cfg["column"]] = cfg["method"]
    return DriftResult(drift_share=share, drifted_columns=count, dataset_drift=share >= DATASET_DRIFT_SHARE,
                       scores=scores, methods=methods, snapshot=snapshot)

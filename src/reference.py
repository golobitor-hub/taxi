"""Стадия DVC `reference`: эталонная выборка для мониторинга сдвигов.

Эталон — случайные строки holdout (последний по времени период, модель его не видела) с прогнозом
финальной модели. С ним сервис мониторинга сравнивает поступающие в API запросы.
"""
import argparse

import joblib
import pandas as pd

from src.drift import monitoring_frame
from src.utils import PROJECT_ROOT, ensure_parent, load_params


def main(params_path: str) -> None:
    params = load_params(params_path)
    cfg = params["monitoring"]
    fdir = PROJECT_ROOT / params["data"]["features_dir"]
    X = pd.read_parquet(fdir / "X_holdout.parquet").sample(cfg["reference_size"], random_state=params["seed"])
    model = joblib.load(PROJECT_ROOT / "models" / "final_model.joblib")
    proba = model.predict_proba(X[model.feature_names_in_])[:, 1]
    ref = monitoring_frame(X, proba)
    out = ensure_parent(PROJECT_ROOT / cfg["reference_path"])
    ref.to_parquet(out, index=False)
    print(f"Эталон: {ref.shape} -> {out}; средняя вероятность аномалии {proba.mean():.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--params", default=str(PROJECT_ROOT / "params.yaml"))
    main(ap.parse_args().params)

"""Стадия DVC `ct_base`: исторические данные с ответами для непрерывного обучения.

Сервис переобучения (ct/trainer_service.py) учит новую модель на свежих размеченных поездках из журнала
и на этой выборке из train+calibration: без истории модель, обученная на нескольких тысячах свежих поездок,
забыла бы закономерности, которых в свежем окне просто не встретилось.
"""
import argparse

import pandas as pd

from src.utils import PROJECT_ROOT, ensure_parent, load_params


def main(params_path: str) -> None:
    params = load_params(params_path)
    cfg = params["ct"]
    fdir = PROJECT_ROOT / params["data"]["features_dir"]
    parts = []
    for name in ("train", "cal"):
        X = pd.read_parquet(fdir / f"X_{name}.parquet")
        X["is_anomaly"] = pd.read_parquet(fdir / f"meta_{name}.parquet")["is_anomaly"].to_numpy()
        parts.append(X)
    base = pd.concat(parts).sample(cfg["base_size"], random_state=params["seed"]).reset_index(drop=True)
    out = ensure_parent(PROJECT_ROOT / cfg["base_path"])
    base.to_parquet(out, index=False)
    print(f"История для переобучения: {base.shape}, аномалий {base['is_anomaly'].mean():.2%} -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--params", default=str(PROJECT_ROOT / "params.yaml"))
    main(ap.parse_args().params)

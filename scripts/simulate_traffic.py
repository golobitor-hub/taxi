"""Генератор трафика для API: реальные поездки из test.csv, в том числе со сдвигом распределений.

    python scripts/simulate_traffic.py --mode normal  --rps 20 --duration 120
    python scripts/simulate_traffic.py --mode airport --rps 20 --duration 120   # сдвиг: ночью в аэропорт JFK
    python scripts/simulate_traffic.py --mode groups  --invalid 0.05            # сдвиг: 4-6 пассажиров + 5 % ошибок

Режимы:
  normal  — поездки из test.csv как есть (то же распределение, что и при обучении);
  airport — время посадки 0–5 ч, высадка в аэропорту JFK: сдвиг часа, координат, расстояния и прогноза;
  groups  — 4–6 пассажиров в каждой поездке: сдвиг одной колонки passenger_count.
--invalid — доля намеренно испорченных запросов (для панели ошибок валидации).
"""
import argparse
import json
import time
import urllib.error
import urllib.request
from collections import Counter

import numpy as np
import pandas as pd

FIELDS = ["id", "vendor_id", "pickup_datetime", "passenger_count", "pickup_longitude", "pickup_latitude",
          "dropoff_longitude", "dropoff_latitude", "store_and_fwd_flag"]
JFK = (-73.7781, 40.6413)


def load_trips(path: str, n: int, seed: int) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=FIELDS, parse_dates=["pickup_datetime"]).sample(n, random_state=seed)
    return df.reset_index(drop=True)


def shift(df: pd.DataFrame, mode: str, rng) -> pd.DataFrame:
    df = df.copy()
    if mode == "airport":
        hours = rng.integers(0, 6, len(df))
        df["pickup_datetime"] = df["pickup_datetime"].dt.normalize() + pd.to_timedelta(hours, unit="h") \
            + pd.to_timedelta(rng.integers(0, 3600, len(df)), unit="s")
        df["dropoff_longitude"] = JFK[0] + rng.normal(0, 0.003, len(df))
        df["dropoff_latitude"] = JFK[1] + rng.normal(0, 0.003, len(df))
    elif mode == "groups":
        df["passenger_count"] = rng.integers(4, 7, len(df))
    return df


def corrupt(trip: dict, rng) -> dict:
    kind = rng.integers(0, 4)
    if kind == 0:
        trip["passenger_count"] = 0
    elif kind == 1:
        trip["pickup_longitude"] = 0.0
    elif kind == 2:
        trip["vendor_id"] = 9
    else:
        trip["trip_duration"] = 900  # утечка целевой переменной
    return trip


def post(url: str, body: dict) -> int:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--data", default="data/raw/test.csv")
    ap.add_argument("--mode", choices=["normal", "airport", "groups"], default="normal")
    ap.add_argument("--rps", type=float, default=20)
    ap.add_argument("--duration", type=float, default=60, help="секунд")
    ap.add_argument("--invalid", type=float, default=0.0, help="доля испорченных запросов")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    n = int(args.rps * args.duration)
    trips = shift(load_trips(args.data, n, args.seed), args.mode, rng)
    trips["pickup_datetime"] = trips["pickup_datetime"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    records = trips.to_dict(orient="records")

    codes = Counter()
    start = time.perf_counter()
    for i, trip in enumerate(records):
        if rng.random() < args.invalid:
            trip = corrupt(trip, rng)
        codes[post(args.url + "/predict", trip)] += 1
        delay = start + (i + 1) / args.rps - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        if (i + 1) % max(1, int(args.rps * 10)) == 0:
            print(f"[{args.mode}] отправлено {i + 1}/{n}, ответы {dict(codes)}", flush=True)
    print(f"[{args.mode}] готово за {time.perf_counter() - start:.0f} с: {dict(codes)}")


if __name__ == "__main__":
    main()

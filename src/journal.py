"""Чтение журнала запросов API (logs/requests.jsonl и файлы после ротации).

Общий модуль сервиса мониторинга и сервиса переобучения. Записи журнала:
  прогноз            — {"status": 200, "input": {...}, "anomaly_probability": ..., "is_anomaly": ..., ...}
  отклонённый запрос — {"status": 422, "errors": [...]}
  ответ              — {"type": "feedback", "id": ..., "trip_duration": ...}
"""
import json
from collections import deque
from pathlib import Path


def read_records(path: Path, max_lines: int) -> list[dict]:
    """Последние max_lines записей журнала любого типа (с учётом файлов после ротации)."""
    path = Path(path)
    rotated = [p for p in path.parent.glob(path.name + ".*") if p.suffix[1:].isdigit()]
    files = sorted(rotated, key=lambda p: -int(p.suffix[1:])) + [path]   # .3, .2, .1 (старые), затем текущий
    tail = deque(maxlen=max_lines)
    for f in files:
        if not f.exists():
            continue
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                try:
                    tail.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # строка, которую API ещё дописывает
    return list(tail)


def is_prediction(rec: dict) -> bool:
    return rec.get("status") == 200 and "input" in rec

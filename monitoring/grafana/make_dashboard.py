"""Генерирует дашборд Grafana monitoring/grafana/dashboards/taxi.json.

Запуск: python monitoring/grafana/make_dashboard.py
"""
import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus"}
PREDICT = 'endpoint=~"/predict.*"'
panels, _id = [], [0]


def nid():
    _id[0] += 1
    return _id[0]


def target(expr, legend="", instant=False):
    return {"datasource": DS, "expr": expr, "legendFormat": legend, "refId": chr(64 + nid() % 26 or 1),
            "instant": instant, "range": not instant}


def row(title, y):
    panels.append({"type": "row", "title": title, "id": nid(), "collapsed": False,
                   "gridPos": {"h": 1, "w": 24, "x": 0, "y": y}, "panels": []})


def stat(title, expr, x, y, w=6, unit="none", steps=None, mappings=None, desc="", decimals=None):
    panels.append({
        "type": "stat", "title": title, "description": desc, "id": nid(), "datasource": DS,
        "gridPos": {"h": 4, "w": w, "x": x, "y": y}, "targets": [target(expr, instant=True)],
        "fieldConfig": {"defaults": {"unit": unit, "decimals": decimals, "mappings": mappings or [],
                                     "thresholds": {"mode": "absolute",
                                                    "steps": steps or [{"color": "green", "value": None}]}},
                        "overrides": []},
        "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                    "colorMode": "background", "graphMode": "none", "textMode": "value", "justifyMode": "center"},
    })


def series(title, targets, x, y, w=12, h=8, unit="none", threshold=None, desc="", stack=False):
    defaults = {"unit": unit, "custom": {"drawStyle": "line", "lineWidth": 2, "fillOpacity": 10,
                                         "showPoints": "never", "spanNulls": True,
                                         "stacking": {"mode": "normal" if stack else "none"}},
                "thresholds": {"mode": "absolute", "steps": [{"color": "green", "value": None}]}}
    if threshold is not None:
        defaults["thresholds"]["steps"].append({"color": "red", "value": threshold})
        defaults["custom"]["thresholdsStyle"] = {"mode": "dashed"}
    panels.append({"type": "timeseries", "title": title, "description": desc, "id": nid(), "datasource": DS,
                   "gridPos": {"h": h, "w": w, "x": x, "y": y}, "targets": targets,
                   "fieldConfig": {"defaults": defaults, "overrides": []},
                   "options": {"legend": {"displayMode": "table", "placement": "right", "calcs": ["lastNotNull"]},
                               "tooltip": {"mode": "multi", "sort": "desc"}}})


def bars(title, expr, x, y, w=12, h=8, threshold=0.1, desc=""):
    panels.append({
        "type": "bargauge", "title": title, "description": desc, "id": nid(), "datasource": DS,
        "gridPos": {"h": h, "w": w, "x": x, "y": y}, "targets": [target(expr, "{{column}}", instant=True)],
        "fieldConfig": {"defaults": {"unit": "none", "decimals": 3, "min": 0,
                                     "thresholds": {"mode": "absolute", "steps": [
                                         {"color": "green", "value": None}, {"color": "red", "value": threshold}]}},
                        "overrides": []},
        "options": {"orientation": "horizontal", "displayMode": "basic", "showUnfilled": True,
                    "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False}},
    })


# --- сервис ---------------------------------------------------------------------------------------------
row("Сервис инференса (метрики API)", 0)
stat("Запросов в секунду", f"sum(rate(api_requests_total{{{PREDICT}}}[1m]))", 0, 1, decimals=1)
stat("Доля прогнозов-аномалий (5 мин)",
     'sum(rate(api_predictions_total{result="anomaly"}[5m])) / sum(rate(api_predictions_total[5m]))', 6, 1,
     unit="percentunit", steps=[{"color": "green", "value": None}, {"color": "orange", "value": 0.3},
                                {"color": "red", "value": 0.5}],
     desc="При обучении (holdout) модель помечала около 21 % поездок")
stat("Отклонено валидацией (5 мин)",
     f'sum(rate(api_requests_total{{{PREDICT},status="422"}}[5m])) / sum(rate(api_requests_total{{{PREDICT}}}[5m]))',
     12, 1, unit="percentunit", steps=[{"color": "green", "value": None}, {"color": "orange", "value": 0.01},
                                       {"color": "red", "value": 0.05}])
stat("Время ответа p95",
     'histogram_quantile(0.95, sum by (le) (rate(api_request_latency_seconds_bucket{endpoint="/predict"}[5m])))',
     18, 1, unit="s", steps=[{"color": "green", "value": None}, {"color": "red", "value": 0.5}])
series("Запросы к /predict по коду ответа",
       [target(f"sum by (status) (rate(api_requests_total{{{PREDICT}}}[1m]))", "HTTP {{status}}")],
       0, 5, unit="reqps", stack=True)
series("Ошибки валидации по полям",
       [target("sum by (field, error_type) (rate(api_validation_errors_total[1m]))", "{{field}}: {{error_type}}")],
       12, 5, unit="reqps")

# --- дрейф ----------------------------------------------------------------------------------------------
row("Сдвиги распределений (Evidently, окно последних запросов против эталона)", 13)
stat("Доля сдвинувшихся колонок", "drift_share", 0, 14, unit="percentunit",
     steps=[{"color": "green", "value": None}, {"color": "orange", "value": 0.15}, {"color": "red", "value": 0.5}])
stat("Сдвиг набора данных", "drift_dataset_drift", 6, 14,
     mappings=[{"type": "value", "options": {"0": {"text": "нет", "color": "green"},
                                              "1": {"text": "ЕСТЬ", "color": "red"}}}],
     desc="Доля сдвинувшихся колонок ≥ 50 %")
stat("Запросов в окне", "drift_window_rows", 12, 14,
     steps=[{"color": "orange", "value": None}, {"color": "green", "value": 500}],
     desc="Пока в журнале меньше 500 прогнозов, дрейф не считается")
stat("Средняя вероятность аномалии: окно / эталон",
     'drift_anomaly_probability_mean{dataset="current"}'
     ' / ignoring(dataset) drift_anomaly_probability_mean{dataset="reference"}',
     18, 14, decimals=2, steps=[{"color": "green", "value": None}, {"color": "orange", "value": 1.5},
                                {"color": "red", "value": 2}])
series("Расстояние до эталона по колонкам (порог 0.1)",
       [target("drift_column_score", "{{column}}")], 0, 18, w=14, h=10, threshold=0.1,
       desc="Числовые колонки — нормированное расстояние Вассерштейна, категориальные — Йенсена–Шеннона")
bars("Текущее расстояние по колонкам", "sort_desc(drift_column_score)", 14, 18, w=10, h=10)
series("Доля сдвинувшихся колонок и средняя вероятность аномалии",
       [target("drift_share", "доля сдвинувшихся колонок"),
        target('drift_anomaly_probability_mean{dataset="current"}', "вероятность аномалии: окно"),
        target('drift_anomaly_probability_mean{dataset="reference"}', "вероятность аномалии: эталон")],
       0, 28, w=24, h=8, unit="percentunit")

dashboard = {"title": "Taxi: инференс и сдвиги", "uid": "taxi-drift", "tags": ["taxi", "drift"],
             "timezone": "browser", "schemaVersion": 39, "version": 1, "editable": True,
             "refresh": "5s", "time": {"from": "now-30m", "to": "now"}, "panels": panels}
out = Path(__file__).parent / "dashboards" / "taxi.json"
out.write_text(json.dumps(dashboard, ensure_ascii=False, indent=2), encoding="utf-8")
print("written", out, len(panels), "panels")

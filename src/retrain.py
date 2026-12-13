"""Непрерывное обучение (Continuous Training): обучение challenger и сравнение с champion.

Используется сервисом ct/trainer_service.py. Свежие размеченные поездки (прогноз из журнала API +
фактическая длительность из /feedback) упорядочиваются по времени и делятся на три части:
  fit   — самые старые: на них (вместе с историей ct_base) учится challenger;
  calib — следующие: на них подбирается порог challenger (recall ≥ target_recall);
  test  — самые свежие: на них сравниваются champion и challenger.
Challenger выкатывается, только если его PR-AUC на test выше, чем у champion, хотя бы на min_gain.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from src.features import make_features
from src.train import balanced_weights, pick_threshold


def join_feedback(records: list[dict], threshold_sec: float) -> pd.DataFrame:
    """Прогнозы из журнала + фактические ответы (/feedback) по id поездки, в порядке прогнозов.

    Возвращает входные поля, вероятность и решение модели, фактическую длительность и is_anomaly.
    Поездки без ответа отбрасываются; при повторном ответе берётся последний.
    """
    truth, preds = {}, []
    for r in records:
        if r.get("type") == "feedback":
            truth[r["id"]] = r["trip_duration"]
        elif r.get("status") == 200 and "input" in r and r["input"].get("id"):
            preds.append(r)
    rows = []
    for r in preds:
        tid = r["input"]["id"]
        if tid in truth:
            rows.append({**r["input"], "ts": r["ts"], "anomaly_probability": r["anomaly_probability"],
                         "predicted_anomaly": r["is_anomaly"], "model_sha256": r.get("model_sha256"),
                         "trip_duration": truth[tid]})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.drop_duplicates("id", keep="last").reset_index(drop=True)
    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"])
    df["is_anomaly"] = (df["trip_duration"] > threshold_sec).astype("int8")
    return df


def classification_report(y, proba, threshold: float) -> dict:
    y = np.asarray(y)
    pred = (np.asarray(proba) >= threshold).astype(int)
    both = len(np.unique(y)) == 2
    return {"n": int(len(y)), "positives": int(y.sum()),
            "pr_auc": float(average_precision_score(y, proba)) if both else float("nan"),
            "roc_auc": float(roc_auc_score(y, proba)) if both else float("nan"),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)), "threshold": float(threshold)}


@dataclass
class RetrainResult:
    promoted: bool
    reason: str
    sizes: dict = field(default_factory=dict)
    champion: dict = field(default_factory=dict)
    challenger: dict = field(default_factory=dict)
    model: object = None
    threshold: float | None = None


def retrain(base: pd.DataFrame, recent: pd.DataFrame, champion, champion_threshold: float,
            params: dict) -> RetrainResult:
    """base — признаки + is_anomaly (история); recent — результат join_feedback (свежие поездки по времени)."""
    cfg, mp = params["ct"], params["model"]
    target_recall = params["threshold"]["target_recall"]
    n, pos = len(recent), int(recent["is_anomaly"].sum()) if len(recent) else 0
    if n < cfg["min_labeled"] or pos < cfg["min_positives"]:
        return RetrainResult(False, f"мало свежих размеченных данных: {n} поездок, {pos} аномалий "
                                    f"(нужно {cfg['min_labeled']} и {cfg['min_positives']})",
                             sizes={"recent": n, "recent_positives": pos})

    features = list(champion.feature_names_in_)
    X_recent = make_features(recent, params["features"]["destination_known"])[features].reset_index(drop=True)
    y_recent = recent["is_anomaly"].to_numpy()
    n_test, n_calib = int(n * cfg["test_frac"]), int(n * cfg["calib_frac"])
    i_cal, i_test = n - n_test - n_calib, n - n_test
    fit, cal, test = slice(0, i_cal), slice(i_cal, i_test), slice(i_test, n)

    X_train = pd.concat([base[features], X_recent.iloc[fit]], ignore_index=True)
    y_train = pd.Series(np.concatenate([base["is_anomaly"].to_numpy(), y_recent[fit]]))
    recency = np.concatenate([np.ones(len(base)), np.full(i_cal, float(cfg["recent_weight"]))])
    weights = balanced_weights(y_train) * recency

    challenger = HistGradientBoostingClassifier(
        learning_rate=mp["learning_rate"], max_iter=mp["max_iter"], max_leaf_nodes=mp["max_leaf_nodes"],
        min_samples_leaf=mp["min_samples_leaf"], l2_regularization=mp["l2_regularization"], early_stopping=True,
        validation_fraction=mp["validation_fraction"], random_state=params["seed"])
    challenger.fit(X_train, y_train, sample_weight=weights)

    p_cal = challenger.predict_proba(X_recent.iloc[cal])[:, 1]
    if y_recent[cal].sum() == 0:
        return RetrainResult(False, "в части calib нет аномалий — порог подобрать нельзя",
                             sizes={"recent": n, "recent_positives": pos})
    thr, _, _ = pick_threshold(y_recent[cal], p_cal, target_recall)

    X_test, y_test = X_recent.iloc[test], y_recent[test]
    champ = classification_report(y_test, champion.predict_proba(X_test)[:, 1], champion_threshold)
    chall = classification_report(y_test, challenger.predict_proba(X_test)[:, 1], thr)
    sizes = {"base": len(base), "recent": n, "recent_positives": pos, "fit": i_cal, "calib": n_calib,
             "test": n_test, "test_positives": int(y_test.sum()), "challenger_n_iter": int(challenger.n_iter_)}
    gain = chall["pr_auc"] - champ["pr_auc"]
    if not np.isfinite(gain):
        return RetrainResult(False, "в части test только один класс — сравнить модели нельзя", sizes, champ, chall)
    if gain < cfg["min_gain"]:
        return RetrainResult(False, f"challenger не лучше: PR-AUC {chall['pr_auc']:.3f} против "
                                    f"{champ['pr_auc']:.3f} (нужен прирост {cfg['min_gain']})", sizes, champ, chall)
    return RetrainResult(True, f"PR-AUC на свежих данных {champ['pr_auc']:.3f} -> {chall['pr_auc']:.3f}",
                         sizes, champ, chall, challenger, thr)

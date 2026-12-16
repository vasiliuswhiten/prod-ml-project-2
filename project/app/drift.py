"""ML-мониторинг: дрейф входных данных (data drift) и предсказаний (prediction / concept drift proxy).

Эталон (reference) — распределения 60 признаков участника и вероятностей модели на train,
считается скриптом training/build_reference.py и лежит в monitoring/reference.json.
Текущее окно — диалоги, которые сейчас лежат в Redis (история последних 24 ч).
Сравниваем по PSI (Population Stability Index) на квантильных бинах эталона:
    PSI < 0.1 — стабильно, 0.1–0.2 — умеренный сдвиг, > 0.2 — дрейф.
"""
import json

import numpy as np

from .features import FEATURE_NAMES, clip_msgs, participant_features

N_BINS = 10
EPS = 1e-4
PSI_DRIFT = 0.2


def make_bins(values, n_bins=N_BINS):
    """Внутренние границы квантильных бинов. Границы — реальные значения выборки (method="lower"),
    дубликаты убираются, поэтому у бинарных признаков бинов мало."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return []
    edges = np.unique(np.quantile(v, np.linspace(0, 1, n_bins + 1)[1:-1], method="lower"))
    return edges.tolist()


def histogram(values, edges):
    """Доли значений по бинам: (-inf, e0], (e0, e1], ..., (e_k, +inf)."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    counts = np.bincount(np.searchsorted(np.asarray(edges), v, side="left"), minlength=len(edges) + 1)
    return (counts / max(counts.sum(), 1)).tolist()


def psi(ref_share, cur_share):
    r = np.clip(np.asarray(ref_share, dtype=np.float64), EPS, None)
    c = np.clip(np.asarray(cur_share, dtype=np.float64), EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def feature_rows(dialogs):
    """Признаки по каждому участнику, который успел написать хотя бы одну реплику."""
    rows = []
    for msgs in dialogs:
        msgs = clip_msgs(msgs)
        for p in sorted({q for q, _ in msgs}):
            rows.append(participant_features(msgs, p))
    return np.asarray(rows, dtype=np.float64).reshape(-1, len(FEATURE_NAMES))


def predictions(model, dialogs):
    """Вероятности модели для участников, которые писали (как их видит клиент API)."""
    if model is None or not dialogs:
        return np.array([])
    probs = model.predict_dialogs(dialogs)
    return np.array([probs[i, p] for i, msgs in enumerate(dialogs) for p in sorted({q for q, _ in msgs})])


def build_reference(dialogs, model=None):
    F = feature_rows(dialogs)
    ref = {"n_rows": int(len(F)), "features": {}}
    for j, name in enumerate(FEATURE_NAMES):
        edges = make_bins(F[:, j])
        ref["features"][name] = {"edges": edges, "share": histogram(F[:, j], edges)}
    p = predictions(model, dialogs)
    if len(p):
        edges = np.linspace(0.1, 0.9, 9).tolist()
        ref["prediction"] = {"edges": edges, "share": histogram(p, edges), "mean": float(p.mean())}
    return ref


def compare(ref, dialogs, model=None):
    """Отчёт о дрейфе текущего окна относительно эталона."""
    F = feature_rows(dialogs)
    report = {"sample_rows": int(len(F)), "sample_dialogs": len(dialogs), "features": {}}
    if len(F) == 0:
        return report
    for j, name in enumerate(FEATURE_NAMES):
        r = ref["features"][name]
        report["features"][name] = psi(r["share"], histogram(F[:, j], r["edges"]))
    vals = list(report["features"].values())
    report["drifted_share"] = float(np.mean([v > PSI_DRIFT for v in vals]))
    report["psi_max"] = float(max(vals))
    p = predictions(model, dialogs)
    if len(p) and "prediction" in ref:
        report["prediction_psi"] = psi(ref["prediction"]["share"], histogram(p, ref["prediction"]["edges"]))
        report["prediction_mean"] = float(p.mean())
        report["prediction_mean_ref"] = ref["prediction"]["mean"]
    return report


def load_reference(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

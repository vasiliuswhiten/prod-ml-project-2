"""Обучение модели, CV-оценка и сабмит для Kaggle.

    python training/train.py --data data --out model.joblib --cv --submission submission.csv
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from app.model import BotModel  # noqa: E402


def load_dialogs(path):
    raw = json.load(open(path, encoding="utf-8"))
    ids, dialogs = [], []
    for d, msgs in raw.items():
        msgs = sorted(msgs, key=lambda m: m["message"])
        ids.append(d)
        dialogs.append([(m["participant_index"], m["text"]) for m in msgs])
    return ids, dialogs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="model.joblib")
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--submission")
    a = ap.parse_args()

    ids, dialogs = load_dialogs(os.path.join(a.data, "train.json"))
    yt = pd.read_csv(os.path.join(a.data, "ytrain.csv"))
    lab = {(r.dialog_id, r.participant_index): r.is_bot for r in yt.itertuples()}
    y = np.array([lab[(d, p)] for d in ids for p in (0, 1)])
    groups = np.repeat(np.arange(len(ids)), 2)

    if a.cv:
        oof = np.zeros(len(y))
        for k, (tr_d, va_d) in enumerate(GroupKFold(5).split(np.arange(len(ids)), groups=np.arange(len(ids)))):
            tr_r = np.stack([2 * tr_d, 2 * tr_d + 1], 1).ravel()
            va_r = np.stack([2 * va_d, 2 * va_d + 1], 1).ravel()
            m = BotModel().fit([dialogs[i] for i in tr_d], y[tr_r], groups[tr_r])
            oof[va_r] = m.predict_dialogs([dialogs[i] for i in va_d]).ravel()
            print(f"fold {k}: logloss={log_loss(y[va_r], oof[va_r]):.4f}", flush=True)
        print(f"CV logloss: {log_loss(y, oof):.4f}")

    model = BotModel().fit(dialogs, y, groups)
    joblib.dump(model, a.out, compress=3)
    print("saved", a.out, os.path.getsize(a.out) // 1024, "KB")

    if a.submission:
        tids, tdialogs = load_dialogs(os.path.join(a.data, "test.json"))
        pred = model.predict_dialogs(tdialogs)
        pm = {f"{d}_{p}": pred[i, p] for i, d in enumerate(tids) for p in (0, 1)}
        sub = pd.read_csv(os.path.join(a.data, "ytest.csv"))[["ID"]]
        sub["is_bot"] = sub.ID.map(pm).fillna(0.5)
        sub.to_csv(a.submission, index=False)
        print("submission", a.submission, len(sub))


if __name__ == "__main__":
    main()

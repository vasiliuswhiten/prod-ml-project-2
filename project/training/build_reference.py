"""Эталонные распределения для мониторинга дрейфа (monitoring/reference.json).

    python training/build_reference.py --data data --model model.joblib --out monitoring/reference.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from app.drift import build_reference  # noqa: E402
from training.train import load_dialogs  # noqa: E402


def main(argv=None):
    import joblib
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", default="model.joblib")
    ap.add_argument("--out", default="monitoring/reference.json")
    a = ap.parse_args(argv)
    _, dialogs = load_dialogs(os.path.join(a.data, "train.json"))
    model = joblib.load(a.model).compile() if a.model and os.path.exists(a.model) else None
    ref = build_reference(dialogs, model)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(ref, f, ensure_ascii=False, indent=1)
    print("saved", a.out, "rows:", ref["n_rows"], "prediction:", "prediction" in ref)
    return ref


if __name__ == "__main__":
    main()

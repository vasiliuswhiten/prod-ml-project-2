"""Конвертация обученной модели в ONNX со сверкой на реальных диалогах.

    python training/export_onnx.py --model model.joblib --out model.onnx --data data

Сам граф строится в app/onnx_export.py (там же подробности и подготовка model repository
для Triton). Здесь — сверка на train-диалогах, если они есть, иначе на встроенных примерах.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from app.onnx_export import SAMPLE_DIALOGS, OnnxBotModel, build_onnx, export  # noqa: E402,F401


def _load_dialogs(data_dir, limit):
    path = os.path.join(data_dir, "train.json")
    if not os.path.exists(path):
        return None
    raw = json.load(open(path, encoding="utf-8"))
    out = []
    for msgs in list(raw.values())[:limit]:
        msgs = sorted(msgs, key=lambda m: m["message"])
        out.append([(m["participant_index"], m["text"]) for m in msgs])
    return out


def main(argv=None):
    import joblib
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model.joblib")
    ap.add_argument("--out", default="model.onnx")
    ap.add_argument("--data", default="data")
    ap.add_argument("--n", type=int, default=300, help="сколько диалогов использовать для сверки")
    a = ap.parse_args(argv)
    model = joblib.load(a.model)
    dialogs = _load_dialogs(a.data, a.n) or SAMPLE_DIALOGS
    report = export(model, a.out, dialogs)
    print(json.dumps(report, ensure_ascii=False))
    return report


if __name__ == "__main__":
    main()

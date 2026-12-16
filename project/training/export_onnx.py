"""Конвертация обученной модели в ONNX и проверка, что ответы совпадают с sklearn.

    python training/export_onnx.py --model model.joblib --out model.onnx --data data

Что уходит в ONNX: вся числовая часть ансамбля одним графом — две логрегрессии,
градиентный бустинг, три стекинг-бустинга, блендинг и клиппинг. Входы, пороги деревьев
и веса листьев в float64; сумма по деревьям у TreeEnsembleRegressor отдаётся в float32,
поэтому расхождение с sklearn ~1e-7.

Что остаётся в Python: ручные признаки (features.py) и char_wb TF-IDF. Токенизация
char_wb (n-граммы внутри слов с паддингом пробелами) не воспроизводится оператором
ONNX TfIdfVectorizer один в один, а расхождения в словаре дали бы другие вероятности.

Входы графа:  X_lr   [N, d_lr]   — TF-IDF своих/чужих реплик + стандартизованные числа (для LR)
              X_text [N, d_text] — TF-IDF своих/чужих реплик (для текстовой LR стекинга)
              F      [N, 120]    — числовые признаки участника и собеседника
Выход:        is_bot [N]         — вероятность бота; строки идут парами (участник 0, 1).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from app.model import build_rows  # noqa: E402

D = TensorProto.DOUBLE
OPSET = [helper.make_opsetid("", 17), helper.make_opsetid("ai.onnx.ml", 3)]


class _G:
    """Маленький помощник для сборки графа: уникальные имена узлов и констант."""

    def __init__(self):
        self.nodes, self.inits, self.k = [], [], 0

    def name(self, p):
        self.k += 1
        return f"{p}_{self.k}"

    def const(self, arr, p="c"):
        n = self.name(p)
        self.inits.append(numpy_helper.from_array(np.asarray(arr), n))
        return n

    def op(self, op_type, inputs, domain="", **attrs):
        out = self.name(op_type.lower())
        self.nodes.append(helper.make_node(op_type, inputs, [out], name=out, domain=domain, **attrs))
        return out


def _lr_proba(g, x, lr):
    """sigmoid(x @ w + b) -> [N, 1]."""
    w = g.const(lr.coef_.T.astype(np.float64), "w")
    b = g.const(lr.intercept_.astype(np.float64), "b")
    return g.op("Sigmoid", [g.op("Add", [g.op("MatMul", [x, w]), b])])


def _trees(g, x, est):
    """HistGradientBoostingClassifier -> TreeEnsembleRegressor (сырой логит) + Sigmoid -> [N, 1]."""
    a = {k: [] for k in ("treeids", "nodeids", "featureids", "modes", "values", "true", "false", "miss")}
    t_tree, t_node, t_w = [], [], []
    for ti, pred in enumerate(est._predictors):
        nodes = pred[0].nodes
        if nodes["is_categorical"].any():
            raise ValueError("categorical splits are not supported")
        for ni, nd in enumerate(nodes):
            leaf = bool(nd["is_leaf"])
            a["treeids"].append(ti)
            a["nodeids"].append(ni)
            a["featureids"].append(0 if leaf else int(nd["feature_idx"]))
            a["modes"].append("LEAF" if leaf else "BRANCH_LEQ")  # sklearn: x <= thr -> налево
            a["values"].append(0.0 if leaf else float(nd["num_threshold"]))
            a["true"].append(0 if leaf else int(nd["left"]))
            a["false"].append(0 if leaf else int(nd["right"]))
            a["miss"].append(0 if leaf else int(nd["missing_go_to_left"]))
            if leaf:
                t_tree.append(ti)
                t_node.append(ni)
                t_w.append(float(nd["value"]))
    base = float(np.ravel(est._baseline_prediction)[0])
    raw = g.name("tree")
    g.nodes.append(helper.make_node(
        "TreeEnsembleRegressor", [x], [raw], name=raw, domain="ai.onnx.ml",
        n_targets=1, aggregate_function="SUM", post_transform="NONE",
        nodes_treeids=a["treeids"], nodes_nodeids=a["nodeids"], nodes_featureids=a["featureids"],
        nodes_modes=a["modes"], nodes_truenodeids=a["true"], nodes_falsenodeids=a["false"],
        nodes_missing_value_tracks_true=a["miss"],
        # пороги и веса листьев в float64 — как в sklearn
        nodes_values_as_tensor=numpy_helper.from_array(np.array(a["values"], np.float64)),
        target_treeids=t_tree, target_nodeids=t_node, target_ids=[0] * len(t_tree),
        target_weights_as_tensor=numpy_helper.from_array(np.array(t_w, np.float64)),
        base_values_as_tensor=numpy_helper.from_array(np.array([base], np.float64)),
    ))
    # выход TreeEnsembleRegressor по стандарту всегда float32 -> возвращаемся в float64
    return g.op("Sigmoid", [g.op("Cast", [raw], to=D)])


def build_onnx(model):
    """Собирает ONNX-граф числовой части BotModel."""
    g = _G()
    d_lr, d_text = model.lr.m.coef_.shape[1], model.text.m.coef_.shape[1]
    n_f = model.gb.n_features_in_
    inputs = [helper.make_tensor_value_info("X_lr", D, ["N", d_lr]),
              helper.make_tensor_value_info("X_text", D, ["N", d_text]),
              helper.make_tensor_value_info("F", D, ["N", n_f])]

    p_lr = _lr_proba(g, "X_lr", model.lr.m)
    p_gb = _trees(g, "F", model.gb)

    # логит текстовой LR (с тем же клиппингом, что _logit) и он же у собеседника
    p_t = g.op("Clip", [_lr_proba(g, "X_text", model.text.m), g.const(np.float64(1e-4)), g.const(np.float64(1 - 1e-4))])
    lt = g.op("Log", [g.op("Div", [p_t, g.op("Sub", [g.const(np.float64(1.0)), p_t])])])
    pairs = g.op("Reshape", [lt, g.const(np.array([-1, 2], np.int64))])
    swapped = g.op("Slice", [pairs, g.const(np.array([-1], np.int64)), g.const(np.array([-3], np.int64)),
                             g.const(np.array([1], np.int64)), g.const(np.array([-1], np.int64))])
    lt_sw = g.op("Reshape", [swapped, g.const(np.array([-1, 1], np.int64))])
    xs = g.op("Concat", ["F", lt, lt_sw], axis=1)

    st = [_trees(g, xs, m) for m in model.stack]
    p_st = g.op("Div", [g.op("Sum", st), g.const(np.float64(len(st)))])

    blend = g.op("Sum", [g.op("Mul", [p_lr, g.const(np.float64(0.25))]),
                         g.op("Mul", [p_gb, g.const(np.float64(0.25))]),
                         g.op("Mul", [p_st, g.const(np.float64(0.5))])])
    clipped = g.op("Clip", [blend, g.const(np.float64(0.005)), g.const(np.float64(0.995))])
    g.nodes.append(helper.make_node("Reshape", [clipped, g.const(np.array([-1], np.int64))], ["is_bot"], name="out"))

    graph = helper.make_graph(g.nodes, "bot_detector", inputs,
                              [helper.make_tensor_value_info("is_bot", D, ["N"])], g.inits)
    m = helper.make_model(graph, opset_imports=OPSET, producer_name="bot-detector")
    m.ir_version = 8
    onnx.checker.check_model(m)
    return m


def onnx_inputs(model, dialogs):
    """Python-часть пайплайна: признаки и TF-IDF -> словарь входов ONNX-графа."""
    own, oth, Fp = build_rows(dialogs)
    return {"X_lr": model.lr._X(own, oth, Fp, False).toarray().astype(np.float64),
            "X_text": model.text._X(own, oth, None, False).toarray().astype(np.float64),
            "F": np.asarray(Fp, np.float64)}


class OnnxBotModel:
    """Тот же интерфейс predict_dialogs, что у BotModel, но числовая часть считается onnxruntime."""

    def __init__(self, model, onnx_path):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.model = model
        self.sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])

    def predict_dialogs(self, dialogs):
        return self.sess.run(["is_bot"], onnx_inputs(self.model, dialogs))[0].reshape(-1, 2)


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


def export(model, out_path, dialogs, tol=1e-6):
    """Сохраняет ONNX и сверяет его с sklearn на dialogs. Возвращает отчёт."""
    proto = build_onnx(model)
    onnx.save(proto, out_path)
    ref = model.predict_dialogs(dialogs)
    om = OnnxBotModel(model, out_path)
    got = om.predict_dialogs(dialogs)
    diff = float(np.abs(ref - got).max())
    one = dialogs[:1]
    t = time.perf_counter()
    for _ in range(20):
        om.predict_dialogs(one)
    ms = (time.perf_counter() - t) / 20 * 1000
    report = {"path": out_path, "size_mb": round(os.path.getsize(out_path) / 1e6, 2),
              "checked_dialogs": len(dialogs), "max_abs_diff": diff, "onnx_ms_per_dialog": round(ms, 2)}
    if diff > tol:
        raise AssertionError(f"ONNX differs from sklearn: max diff {diff}")
    return report


def main(argv=None):
    import joblib
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model.joblib")
    ap.add_argument("--out", default="model.onnx")
    ap.add_argument("--data", default="data")
    ap.add_argument("--n", type=int, default=300, help="сколько диалогов использовать для сверки")
    a = ap.parse_args(argv)
    model = joblib.load(a.model)
    dialogs = _load_dialogs(a.data, a.n) or [[(0, "привет"), (1, "Здравствуйте! Чем могу помочь?"), (0, "ты бот?")]]
    report = export(model, a.out, dialogs)
    print(json.dumps(report, ensure_ascii=False))
    return report


if __name__ == "__main__":
    main()

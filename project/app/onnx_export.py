"""Конвертация числовой части BotModel в ONNX и подготовка model repository для NVIDIA Triton.

    python -m app.onnx_export --model /models/model.joblib --repo /model_repository

Что уходит в ONNX — вся числовая часть ансамбля одним графом: две логрегрессии,
градиентный бустинг, три стекинг-бустинга, блендинг и клиппинг. Входы, веса, пороги
деревьев и веса листьев в float64; сумма по деревьям у TreeEnsembleRegressor отдаётся
в float32, поэтому расхождение с sklearn ~1e-8.

Что остаётся в Python (BotModel.head_inputs): ручные признаки и char_wb TF-IDF.
Токенизацию char_wb оператор ONNX TfIdfVectorizer один в один не воспроизводит,
а расхождение словаря дало бы другие вероятности.

Входы графа:  tfidf_idx [K] int64, tfidf_val [K] double, tfidf_row [K] int64
                  — разреженный TF-IDF своих и (×0.5) чужих реплик, общий для обеих LR;
              F [N, 120] double — числовые признаки участника и собеседника.
Выход:        is_bot [N] double; строки идут парами (участник 0, 1).

Модуль импортирует onnx — он есть только в образе triton-export и в окружении обучения.
"""
import argparse
import json
import os
import time

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

D = TensorProto.DOUBLE
OPSET = [helper.make_opsetid("", 17), helper.make_opsetid("ai.onnx.ml", 3)]
MODEL_NAME = "bot_head"
INPUTS = [("tfidf_idx", "INT64", [-1]), ("tfidf_val", "FP64", [-1]), ("tfidf_row", "INT64", [-1]),
          ("F", "FP64", [-1, 120])]
SAMPLE_DIALOGS = [
    [(0, "привет"), (1, "Здравствуйте! Чем могу помочь?"), (0, "ты бот?"), (1, "Нет, я человек.")],
    [(1, "ну что"), (0, "ну что"), (1, "ахах повторяешь)"), (0, "Повторяю.\n\nПовторяю.")],
    [(0, "")],
    [(1, "🙂" * 20), (1, "x" * 6000)],
]


class _G:
    """Помощник для сборки графа: уникальные имена узлов и констант."""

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


def _sparse_dot(g, zeros, w):
    """Построчное скалярное произведение разреженного TF-IDF на вектор весов w -> [N, 1]."""
    prod = g.op("Mul", [g.op("Gather", [g.const(np.asarray(w, np.float64), "w"), "tfidf_idx"]), "tfidf_val"])
    s = g.op("ScatterElements", [zeros, "tfidf_row", prod], axis=0, reduction="add")
    return g.op("Unsqueeze", [s, g.const(np.array([1], np.int64))])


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
        nodes_values_as_tensor=numpy_helper.from_array(np.array(a["values"], np.float64)),
        target_treeids=t_tree, target_nodeids=t_node, target_ids=[0] * len(t_tree),
        target_weights_as_tensor=numpy_helper.from_array(np.array(t_w, np.float64)),
        base_values_as_tensor=numpy_helper.from_array(np.array([base], np.float64)),
    ))
    # выход TreeEnsembleRegressor по стандарту всегда float32 -> возвращаемся в float64
    return g.op("Sigmoid", [g.op("Cast", [raw], to=D)])


def check_compatible(model):
    """Граф использует один разреженный TF-IDF для обеих LR — словари обязаны совпадать."""
    for a in ("v1", "v2"):
        x, y = getattr(model.lr, a), getattr(model.text, a)
        if x.vocabulary_ != y.vocabulary_ or not np.array_equal(x.idf_, y.idf_):
            raise ValueError(f"TF-IDF {a} differs between lr and text models")
    d_text = model.text.m.coef_.shape[1]
    if model.lr.m.coef_.shape[1] != d_text + model.gb.n_features_in_:
        raise ValueError("unexpected lr feature layout")


def build_onnx(model):
    """Собирает ONNX-граф числовой части BotModel."""
    check_compatible(model)
    g = _G()
    n_f = model.gb.n_features_in_
    d_text = model.text.m.coef_.shape[1]
    inputs = [helper.make_tensor_value_info("tfidf_idx", TensorProto.INT64, ["K"]),
              helper.make_tensor_value_info("tfidf_val", D, ["K"]),
              helper.make_tensor_value_info("tfidf_row", TensorProto.INT64, ["K"]),
              helper.make_tensor_value_info("F", D, ["N", n_f])]
    n = g.op("Slice", [g.op("Shape", ["F"]), g.const(np.array([0], np.int64)), g.const(np.array([1], np.int64))])
    zeros = g.op("ConstantOfShape", [n], value=numpy_helper.from_array(np.array([0.0], np.float64)))

    # LR(текст + числа): TF-IDF-часть разреженно, числа — StandardScaler + MatMul
    w_lr = model.lr.m.coef_[0]
    sc = model.lr.sc
    f_std = g.op("Div", [g.op("Sub", ["F", g.const(sc.mean_.astype(np.float64))]),
                         g.const(sc.scale_.astype(np.float64))])
    z_lr = g.op("Add", [_sparse_dot(g, zeros, w_lr[:d_text]),
                        g.op("MatMul", [f_std, g.const(w_lr[d_text:].reshape(-1, 1).astype(np.float64))])])
    p_lr = g.op("Sigmoid", [g.op("Add", [z_lr, g.const(model.lr.m.intercept_.astype(np.float64))])])
    p_gb = _trees(g, "F", model.gb)

    # логит текстовой LR (с тем же клиппингом, что _logit) и он же у собеседника
    p_t = g.op("Sigmoid", [g.op("Add", [_sparse_dot(g, zeros, model.text.m.coef_[0]),
                                        g.const(model.text.m.intercept_.astype(np.float64))])])
    p_t = g.op("Clip", [p_t, g.const(np.float64(1e-4)), g.const(np.float64(1 - 1e-4))])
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

    graph = helper.make_graph(g.nodes, MODEL_NAME, inputs,
                              [helper.make_tensor_value_info("is_bot", D, ["N"])], g.inits)
    m = helper.make_model(graph, opset_imports=OPSET, producer_name="bot-detector")
    m.ir_version = 8  # читается onnxruntime из Triton 24.x
    onnx.checker.check_model(m)
    return m


def triton_config(instances=2):
    """config.pbtxt для onnxruntime-бэкенда Triton (CPU, без батчинга: длина K у запросов разная)."""
    tp = {"INT64": "TYPE_INT64", "FP64": "TYPE_FP64"}
    ins = ",\n".join(f'  {{ name: "{n}", data_type: {tp[t]}, dims: {d} }}' for n, t, d in INPUTS)
    return (f'name: "{MODEL_NAME}"\nbackend: "onnxruntime"\nmax_batch_size: 0\n'
            f"input [\n{ins}\n]\n"
            'output [\n  { name: "is_bot", data_type: TYPE_FP64, dims: [ -1 ] }\n]\n'
            f"instance_group [ {{ kind: KIND_CPU, count: {instances} }} ]\n"
            'parameters { key: "intra_op_thread_count" value: { string_value: "1" } }\n'
            'parameters { key: "inter_op_thread_count" value: { string_value: "1" } }\n')


class OnnxBotModel:
    """Тот же интерфейс predict_dialogs, что у BotModel, но числовая часть считается onnxruntime."""

    def __init__(self, model, onnx_path):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.model = model
        self.sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])

    def predict_dialogs(self, dialogs):
        return self.sess.run(["is_bot"], self.model.head_inputs(dialogs))[0].reshape(-1, 2)


def export(model, out_path, dialogs, tol=1e-6):
    """Сохраняет ONNX и сверяет его с sklearn на dialogs. Возвращает отчёт."""
    tmp = out_path + ".tmp"
    onnx.save(build_onnx(model), tmp)
    ref = model.predict_dialogs(dialogs)
    om = OnnxBotModel(model, tmp)
    diff = float(np.abs(ref - om.predict_dialogs(dialogs)).max())
    if diff > tol:
        os.remove(tmp)
        raise AssertionError(f"ONNX differs from sklearn: max diff {diff}")
    t = time.perf_counter()
    for _ in range(20):
        om.predict_dialogs(dialogs[:1])
    ms = (time.perf_counter() - t) / 20 * 1000
    os.replace(tmp, out_path)
    return {"path": out_path, "size_mb": round(os.path.getsize(out_path) / 1e6, 2), "checked_dialogs": len(dialogs),
            "max_abs_diff": diff, "onnx_ms_per_dialog": round(ms, 2)}


def write_repository(model, repo, dialogs=None, instances=2):
    """Model repository Triton: <repo>/bot_head/{config.pbtxt, 1/model.onnx}."""
    d = os.path.join(repo, MODEL_NAME)
    os.makedirs(os.path.join(d, "1"), exist_ok=True)
    report = export(model, os.path.join(d, "1", "model.onnx"), dialogs or SAMPLE_DIALOGS)
    with open(os.path.join(d, "config.pbtxt"), "w") as f:
        f.write(triton_config(instances))
    return report


def main(argv=None):  # точка входа контейнера triton-export
    import joblib
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.getenv("MODEL_PATH", "/models/model.joblib"))
    ap.add_argument("--repo", default="/model_repository")
    ap.add_argument("--instances", type=int, default=int(os.getenv("TRITON_INSTANCES", "2")))
    a = ap.parse_args(argv)
    report = write_repository(joblib.load(a.model), a.repo, instances=a.instances)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return report


if __name__ == "__main__":  # pragma: no cover
    main()

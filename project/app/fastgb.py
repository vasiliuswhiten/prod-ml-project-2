"""Быстрый предиктор для обученного HistGradientBoostingClassifier (бинарная классификация).

sklearn тратит ~3 мс на predict_proba одной строки для 400 деревьев. Здесь все деревья
сложены в общие массивы и обходятся одновременно на numpy: результат тот же, но в разы быстрее.
"""
import numpy as np


class FastHGB:
    def __init__(self, est):
        trees = [p[0].nodes for p in est._predictors]
        n = max(len(t) for t in trees)
        T = len(trees)
        self.feat = np.zeros((T, n), np.int64)
        self.thr = np.zeros((T, n), np.float64)
        self.left = np.zeros((T, n), np.int64)
        self.right = np.zeros((T, n), np.int64)
        self.miss_left = np.zeros((T, n), bool)
        self.leaf = np.ones((T, n), bool)
        self.value = np.zeros((T, n), np.float64)
        for i, t in enumerate(trees):
            k = len(t)
            if t["is_categorical"].any():
                raise ValueError("categorical splits are not supported")
            self.feat[i, :k] = t["feature_idx"]
            self.thr[i, :k] = t["num_threshold"]
            self.left[i, :k] = t["left"]
            self.right[i, :k] = t["right"]
            self.miss_left[i, :k] = t["missing_go_to_left"]
            self.leaf[i, :k] = t["is_leaf"]
            self.value[i, :k] = t["value"]
        self.depth = int(max(t["depth"].max() for t in trees))
        self.base = float(np.ravel(est._baseline_prediction)[0])
        self.rows = np.arange(T)[:, None]

    def predict_proba1(self, X):
        """Вероятность класса 1 для строк X (n_rows, n_features)."""
        X = np.asarray(X, dtype=np.float64)
        R = X.shape[0]
        node = np.zeros((len(self.feat), R), np.int64)
        cols = np.arange(R)[None, :]
        for _ in range(self.depth):
            leaf = self.leaf[self.rows, node]
            if leaf.all():
                break
            f = self.feat[self.rows, node]
            x = X[cols, f]
            go_left = np.where(np.isnan(x), self.miss_left[self.rows, node], x <= self.thr[self.rows, node])
            nxt = np.where(go_left, self.left[self.rows, node], self.right[self.rows, node])
            node = np.where(leaf, node, nxt)
        raw = self.base + self.value[self.rows, node].sum(0)
        return 1.0 / (1.0 + np.exp(-raw))

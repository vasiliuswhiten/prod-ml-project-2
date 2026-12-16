"""Модель: ансамбль из TF-IDF+LogReg, градиентного бустинга и стекинга.

Каждый диалог даёт две строки (участник 0 и 1); признаки строки — свои признаки
плюс признаки собеседника.
"""
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from .features import clip_msgs, dialog_texts, participant_features


def _tfidf():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), min_df=2,
                           sublinear_tf=True, max_features=200000, dtype=np.float32)


def _swap(A):
    """Для каждой пары строк (p0, p1) возвращает строки собеседника."""
    return A.reshape(-1, 2, A.shape[1])[:, ::-1].reshape(-1, A.shape[1])


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def build_rows(dialogs):
    """dialogs: список диалогов [(participant_index, text), ...]. Строки по 2 на диалог."""
    own, oth, F = [], [], []
    for msgs in dialogs:
        msgs = clip_msgs(msgs)
        for p in (0, 1):
            o, t = dialog_texts(msgs, p)
            own.append(o)
            oth.append(t)
            F.append(participant_features(msgs, p))
    F = np.asarray(F, dtype=np.float64)
    return own, oth, np.hstack([F, _swap(F)])


class TextLR:
    def __init__(self, C=3.0, with_num=False):
        self.C, self.with_num = C, with_num

    def _X(self, own, oth, Fp, fit):
        if fit:
            self.v1, self.v2 = _tfidf(), _tfidf()
            parts = [self.v1.fit_transform(own), 0.5 * self.v2.fit_transform(oth)]
            if self.with_num:
                self.sc = StandardScaler().fit(Fp)
        else:
            parts = [self.v1.transform(own), 0.5 * self.v2.transform(oth)]
        if self.with_num:
            parts.append(csr_matrix(self.sc.transform(Fp)))
        return hstack(parts).tocsr()

    def fit(self, own, oth, Fp, y):
        self.m = LogisticRegression(C=self.C, max_iter=5000).fit(self._X(own, oth, Fp, True), y)
        return self

    def predict(self, own, oth, Fp):
        return self.m.predict_proba(self._X(own, oth, Fp, False))[:, 1]


def _gb(seed, **kw):
    params = dict(max_iter=400, learning_rate=0.03, max_leaf_nodes=15, l2_regularization=1.0,
                  min_samples_leaf=20, early_stopping=False, random_state=seed)
    params.update(kw)
    return HistGradientBoostingClassifier(**params)


class BotModel:
    """Ансамбль: 0.25 * LR(текст+числа) + 0.25 * GB(числа) + 0.5 * stackGB(числа + OOF текстовой LR)."""

    def fit(self, dialogs, y, groups):
        own, oth, Fp = build_rows(dialogs)
        y = np.asarray(y)
        idx = np.arange(len(y))
        self.lr = TextLR(C=3.0, with_num=True).fit(own, oth, Fp, y)
        self.gb = _gb(0, max_iter=300, learning_rate=0.05, min_samples_leaf=20).fit(Fp, y)
        # OOF-предсказания текстовой модели для обучения стекинга
        oof = np.zeros(len(y))
        for tr, va in GroupKFold(5).split(idx, groups=groups):
            m = TextLR(C=3.0).fit([own[i] for i in tr], [oth[i] for i in tr], None, y[tr])
            oof[va] = m.predict([own[i] for i in va], [oth[i] for i in va], None)
        self.text = TextLR(C=3.0).fit(own, oth, None, y)
        Xs = self._stack_X(Fp, oof)
        self.stack = [_gb(s).fit(Xs, y) for s in range(3)]
        return self

    @staticmethod
    def _stack_X(Fp, text_prob):
        lt = _logit(text_prob)[:, None]
        return np.hstack([Fp, lt, _swap(lt)])

    def compile(self):
        """Готовит быстрые предикторы деревьев (после загрузки весов)."""
        from .fastgb import FastHGB
        self._fast_gb = FastHGB(self.gb)
        self._fast_stack = [FastHGB(m) for m in self.stack]
        return self

    def predict_rows(self, own, oth, Fp):
        p_lr = self.lr.predict(own, oth, Fp)
        Xs = self._stack_X(Fp, self.text.predict(own, oth, None))
        if getattr(self, "_fast_gb", None) is not None:
            p_gb = self._fast_gb.predict_proba1(Fp)
            p_st = np.mean([m.predict_proba1(Xs) for m in self._fast_stack], axis=0)
        else:
            p_gb = self.gb.predict_proba(Fp)[:, 1]
            p_st = np.mean([m.predict_proba(Xs)[:, 1] for m in self.stack], axis=0)
        p = 0.25 * p_lr + 0.25 * p_gb + 0.5 * p_st
        return np.clip(p, 0.005, 0.995)

    def head_inputs(self, dialogs):
        """Входы числовой «головы» ансамбля для ONNX / Triton.

        TF-IDF передаётся разреженно (индекс, значение, номер строки): ~300 ненулевых на строку
        вместо 100k плотных чисел. Словари TF-IDF у LR и текстовой LR совпадают (одни данные,
        одни параметры), поэтому достаточно одного набора — это проверяется при экспорте.
        """
        own, oth, Fp = build_rows(dialogs)
        X = self.text._X(own, oth, None, False)
        row = np.repeat(np.arange(X.shape[0], dtype=np.int64), np.diff(X.indptr))
        idx, val = X.indices.astype(np.int64), X.data.astype(np.float64)
        if len(idx) == 0:  # пустые тензоры не все клиенты/серверы любят: нулевой вклад
            idx, val, row = np.zeros(1, np.int64), np.zeros(1), np.zeros(1, np.int64)
        return {"tfidf_idx": idx, "tfidf_val": val, "tfidf_row": row, "F": np.asarray(Fp, np.float64)}

    def predict_dialogs(self, dialogs):
        """Возвращает массив (n_dialogs, 2) — вероятность бота для участников 0 и 1."""
        return self.predict_rows(*build_rows(dialogs)).reshape(-1, 2)

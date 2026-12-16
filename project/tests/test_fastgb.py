import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from app.fastgb import FastHGB


def test_matches_sklearn_with_nan():
    rnd = np.random.RandomState(0)
    X = rnd.randn(400, 6)
    y = (X[:, 0] + X[:, 1] ** 2 + rnd.randn(400) * 0.3 > 1).astype(int)
    X[rnd.rand(*X.shape) < 0.1] = np.nan
    est = HistGradientBoostingClassifier(max_iter=50, random_state=0).fit(X, y)
    Xt = rnd.randn(200, 6)
    Xt[rnd.rand(*Xt.shape) < 0.1] = np.nan
    assert np.abs(FastHGB(est).predict_proba1(Xt) - est.predict_proba(Xt)[:, 1]).max() < 1e-12


def test_categorical_not_supported():
    rnd = np.random.RandomState(0)
    X = np.c_[rnd.randint(0, 5, 300), rnd.randn(300)]
    y = (X[:, 0] % 2 == 0).astype(int)
    est = HistGradientBoostingClassifier(max_iter=5, categorical_features=[0]).fit(X, y)
    with pytest.raises(ValueError):
        FastHGB(est)

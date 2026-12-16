import numpy as np

from app.model import BotModel, _logit, _swap, build_rows


def test_swap_and_logit():
    A = np.arange(8).reshape(4, 2)
    assert _swap(A).tolist() == [[2, 3], [0, 1], [6, 7], [4, 5]]
    assert abs(_logit(np.array([0.5]))[0]) < 1e-12
    assert np.isfinite(_logit(np.array([0.0, 1.0]))).all()


def test_build_rows_pairs():
    own, oth, Fp = build_rows([[(0, "a"), (1, "b")], [(1, "c")]])
    assert len(own) == len(oth) == Fp.shape[0] == 4
    assert Fp.shape[1] == 120
    assert np.allclose(Fp[0, 60:], Fp[1, :60])  # вторая половина — признаки собеседника


def test_predict_shape_range_determinism(tiny_model, dataset):
    dialogs = dataset[0][:10]
    p = tiny_model.predict_dialogs(dialogs)
    assert p.shape == (10, 2)
    assert np.all((p >= 0.005) & (p <= 0.995))
    assert np.array_equal(p, tiny_model.predict_dialogs(dialogs))


def test_model_learns(tiny_model, dataset):
    dialogs, y, _ = dataset
    p = tiny_model.predict_dialogs(dialogs).ravel()
    assert ((p > 0.5) == y).mean() > 0.9


def test_compiled_equals_sklearn(model_path, dataset):
    import joblib
    slow = joblib.load(model_path)
    fast = joblib.load(model_path).compile()
    dialogs = dataset[0]
    assert np.abs(slow.predict_dialogs(dialogs) - fast.predict_dialogs(dialogs)).max() < 1e-9


def test_edge_dialogs(tiny_model):
    p = tiny_model.predict_dialogs([[(0, "")], [(1, "x" * 50_000)], [(0, "🙂" * 10), (0, "a")]])
    assert p.shape == (3, 2) and np.isfinite(p).all()


def test_fit_returns_self(dataset):
    dialogs, y, groups = dataset
    m = BotModel()
    assert m.fit(dialogs, y, groups) is m

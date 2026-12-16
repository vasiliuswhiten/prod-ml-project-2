"""Скрипты обучения, эталона для мониторинга и экспорта в ONNX на синтетических данных."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from tests.conftest import make_dataset
from training import build_reference, export_onnx, train


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    dialogs, y, _ = make_dataset(40, seed=1)

    def dump(name, ds):
        raw = {f"{name}{i}": [{"message": j, "participant_index": p, "text": t} for j, (p, t) in
                              reversed(list(enumerate(msgs)))]  # порядок в файле не важен
               for i, msgs in enumerate(ds)}
        (d / f"{name}.json").write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        return list(raw)

    ids = dump("train", dialogs)
    pd.DataFrame([{"dialog_id": i, "participant_index": p, "is_bot": int(y[2 * k + p])}
                  for k, i in enumerate(ids) for p in (0, 1)]).to_csv(d / "ytrain.csv", index=False)
    tids = dump("test", make_dataset(8, seed=2)[0])
    test_ids = [f"{i}_{p}" for i in tids for p in (0, 1)] + ["missing_0"]
    pd.DataFrame({"ID": test_ids}).to_csv(d / "ytest.csv", index=False)
    return d


def test_load_dialogs_sorted(data_dir):
    ids, dialogs = train.load_dialogs(str(data_dir / "train.json"))
    assert len(ids) == 40 and dialogs[0] == make_dataset(40, seed=1)[0][0]


def test_train_cv_and_submission(data_dir, tmp_path, monkeypatch, capsys):
    out, sub = tmp_path / "m.joblib", tmp_path / "sub.csv"
    monkeypatch.setattr("sys.argv", ["train.py", "--data", str(data_dir), "--out", str(out), "--cv",
                                     "--submission", str(sub)])
    train.main()
    assert "CV logloss" in capsys.readouterr().out
    s = pd.read_csv(sub)
    assert len(s) == 17 and s.is_bot.between(0, 1).all()
    assert s.is_bot.iloc[-1] == 0.5  # диалога нет в test.json
    assert joblib.load(out).predict_dialogs([[(0, "привет")]]).shape == (1, 2)


def test_build_reference(data_dir, model_path, tmp_path):
    out = tmp_path / "ref.json"
    ref = build_reference.main(["--data", str(data_dir), "--model", model_path, "--out", str(out)])
    # строк по числу участников, которые написали хотя бы одну реплику
    assert json.loads(out.read_text())["n_rows"] == ref["n_rows"] > 40
    assert "prediction" in ref


def test_export_onnx(data_dir, model_path, tmp_path, dataset):
    out = tmp_path / "m.onnx"
    rep = export_onnx.main(["--model", model_path, "--out", str(out), "--data", str(data_dir), "--n", "20"])
    assert rep["max_abs_diff"] < 1e-6 and out.exists()
    om = export_onnx.OnnxBotModel(joblib.load(model_path), str(out))
    dialogs = dataset[0][:10]
    assert np.abs(om.predict_dialogs(dialogs) - joblib.load(model_path).predict_dialogs(dialogs)).max() < 1e-6


def test_export_onnx_without_data(model_path, tmp_path):
    rep = export_onnx.main(["--model", model_path, "--out", str(tmp_path / "m.onnx"), "--data", str(tmp_path)])
    assert rep["checked_dialogs"] == len(export_onnx.SAMPLE_DIALOGS)

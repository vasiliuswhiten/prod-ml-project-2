import runpy

import pytest


@pytest.fixture
def env(monkeypatch, tmp_path):
    dst = tmp_path / "m" / "model.joblib"
    monkeypatch.setenv("S3_BUCKET", "bucket")
    monkeypatch.setenv("S3_MODEL_KEY", "users/x/model.joblib")
    monkeypatch.setenv("MODEL_PATH", str(dst))
    monkeypatch.setattr("time.sleep", lambda s: None)
    return dst


class FakeS3:
    def __init__(self, fail_times=0):
        self.fail_times, self.calls = fail_times, 0

    def download_file(self, bucket, key, path):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise ConnectionError("s3 down")
        assert (bucket, key) == ("bucket", "users/x/model.joblib")
        with open(path, "wb") as f:
            f.write(b"weights")


def run(monkeypatch, s3):
    monkeypatch.setattr("boto3.client", lambda *a, **k: s3)
    with pytest.raises(SystemExit) as e:
        runpy.run_module("app.download", run_name="__main__")
    return e.value.code


def test_downloads_with_retries(monkeypatch, env):
    s3 = FakeS3(fail_times=2)
    assert run(monkeypatch, s3) == 0
    assert env.read_bytes() == b"weights" and s3.calls == 3
    assert not env.with_suffix(".joblib.tmp").exists()


def test_skips_if_present(monkeypatch, env):
    env.parent.mkdir(parents=True)
    env.write_bytes(b"old")
    s3 = FakeS3()
    assert run(monkeypatch, s3) == 0
    assert s3.calls == 0 and env.read_bytes() == b"old"


def test_fails_after_all_retries(monkeypatch, env):
    assert run(monkeypatch, FakeS3(fail_times=100)) == 1
    assert not env.exists()

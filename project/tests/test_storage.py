from app import storage


def test_memory_store_idempotent():
    s = storage.MemoryStore()
    assert s.ping()
    assert s.add("d", 0, 0, "a") == {0: (0, "a")}
    assert s.add("d", 0, 1, "другое") == {0: (0, "a")}  # ретрай не перезаписывает
    assert s.add("d", 1, 1, "b") == {0: (0, "a"), 1: (1, "b")}
    assert s.add("e", 0, 1, "x") == {0: (1, "x")}


def test_redis_store(fake_redis):
    s = storage.RedisStore("redis://fake")
    assert s.ping()
    s.add("d", 1, 1, "второе")
    hist = s.add("d", 0, 0, "первое")
    assert hist == {0: (0, "первое"), 1: (1, "второе")}
    assert s.add("d", 0, 1, "дубль")[0] == (0, "первое")
    assert 0 < fake_redis.ttl("dlg:d") <= storage.TTL_SECONDS


def test_make_store(monkeypatch, fake_redis):
    monkeypatch.delenv("REDIS_URL", raising=False)
    assert isinstance(storage.make_store(), storage.MemoryStore)
    monkeypatch.setenv("REDIS_URL", "redis://fake")
    assert isinstance(storage.make_store(), storage.RedisStore)

"""Хранилище истории диалогов: Redis (общий для всех воркеров) или память (для локальных тестов)."""
import json
import os
import threading

TTL_SECONDS = int(os.getenv("DIALOG_TTL_SECONDS", "86400"))


class MemoryStore:
    def __init__(self):
        self._d = {}
        self._lock = threading.Lock()

    def ping(self):
        return True

    def add(self, dialog_id, idx, participant, text):
        """Сохраняет реплику, если её ещё нет (ретраи не дублируются). Возвращает историю."""
        with self._lock:
            msgs = self._d.setdefault(dialog_id, {})
            msgs.setdefault(idx, (participant, text))
            return dict(msgs)


class RedisStore:
    def __init__(self, url):
        import redis
        from redis.backoff import ExponentialBackoff
        from redis.exceptions import ConnectionError, TimeoutError
        from redis.retry import Retry
        # обрыв соединения / таймаут -> до 3 повторов; HSETNX идемпотентен, повтор безопасен
        self.r = redis.Redis.from_url(url, socket_timeout=5, socket_connect_timeout=5,
                                      retry=Retry(ExponentialBackoff(cap=1, base=0.05), 3),
                                      retry_on_error=[ConnectionError, TimeoutError])

    def ping(self):
        return self.r.ping()

    def add(self, dialog_id, idx, participant, text):
        key = f"dlg:{dialog_id}"
        pipe = self.r.pipeline()
        pipe.hsetnx(key, str(idx), json.dumps([participant, text], ensure_ascii=False))
        pipe.expire(key, TTL_SECONDS)
        pipe.hgetall(key)
        raw = pipe.execute()[2]
        return {int(k): tuple(json.loads(v)) for k, v in raw.items()}


def make_store():
    url = os.getenv("REDIS_URL")
    return RedisStore(url) if url else MemoryStore()

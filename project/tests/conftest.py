"""Общие фикстуры: синтетические диалоги и маленькая модель, обученная за секунды.

Настоящие веса лежат в S3, поэтому тесты (и CI) от них не зависят.
"""
import os
import random
import sys

import joblib
import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from app.model import BotModel  # noqa: E402

HUMAN = ["привет", "как дела?", "ну такое)", "а ты кто", "лол", "да нормально вроде", "щас скину",
         "ахах", "не знаю даже", "ок", "го завтра", "мда", "кто выиграл вчера?", "сплю почти"]
BOT = ["Здравствуйте! Чем я могу вам помочь?", "Это интересный вопрос. Давайте разберёмся подробнее.",
       "Конечно! Вот несколько вариантов:\n\n1. Первый\n2. Второй", "Я понимаю ваши чувства.",
       "**Важно:** учитывайте контекст.", "Спасибо за вопрос! Я с радостью отвечу."]


def make_dialog(rnd, bots):
    """bots: (бот ли участник 0, бот ли участник 1)."""
    msgs = []
    for _ in range(rnd.randint(2, 10)):
        p = rnd.randint(0, 1)
        if bots[p] and msgs and rnd.random() < 0.3:
            text = msgs[-1][1]  # бот иногда повторяет собеседника
        else:
            text = rnd.choice(BOT if bots[p] else HUMAN)
        msgs.append((p, text))
    return msgs


def make_dataset(n=60, seed=0):
    rnd = random.Random(seed)
    dialogs, y = [], []
    for i in range(n):
        bots = [(0, 0), (1, 0), (0, 1), (1, 1)][i % 4]
        dialogs.append(make_dialog(rnd, bots))
        y += list(bots)
    return dialogs, np.array(y), np.repeat(np.arange(n), 2)


@pytest.fixture(scope="session")
def dataset():
    return make_dataset()


@pytest.fixture(scope="session")
def tiny_model(dataset):
    dialogs, y, groups = dataset
    return BotModel().fit(dialogs, y, groups)


@pytest.fixture(scope="session")
def model_path(tiny_model, tmp_path_factory):
    path = str(tmp_path_factory.mktemp("model") / "model.joblib")
    joblib.dump(tiny_model, path)
    return path


@pytest.fixture
def fake_redis(monkeypatch):
    """RedisStore поверх fakeredis вместо настоящего Redis."""
    import fakeredis

    from app import storage
    server = fakeredis.FakeServer()
    monkeypatch.setattr(storage.RedisStore, "__init__",
                        lambda self, url: setattr(self, "r", fakeredis.FakeRedis(server=server)))
    return fakeredis.FakeRedis(server=server)

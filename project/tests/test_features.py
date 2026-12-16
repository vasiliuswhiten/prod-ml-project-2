import numpy as np

from app import features as F


def test_norm_and_trigrams():
    assert F.norm("  Привет \n  МИР ") == "привет мир"
    assert F.trigrams("") == set()
    assert F.trigrams("ab") == {"ab"}
    assert F.trigrams("abcd") == {"abc", "bcd"}


def test_jaccard():
    assert F.jaccard("", "") == 1.0
    assert F.jaccard("привет", "привет") == 1.0
    assert F.jaccard("abc", "xyz") == 0.0


def test_msg_stats():
    s = F.msg_stats("Привет, мир! 123 :)")
    assert len(s) == F.N_STATS == len(F.STAT_NAMES)
    assert s[9] == 1 and s[10] == 0 and s[13] == 1  # с заглавной, без точки в конце, есть ")"
    empty = F.msg_stats("")
    assert empty[11] == 1 and empty[0] == 0


def test_clip_msgs_limits():
    msgs = [(i % 2, "x" * 10_000) for i in range(300)]
    out = F.clip_msgs(msgs)
    assert len(out) == F.MAX_MSGS
    assert all(len(t) == F.MAX_MSG_CHARS for _, t in out)
    assert F.clip_msgs([(1, None)]) == [(1, "")]


def test_participant_features_shape_and_names():
    msgs = [(0, "привет"), (1, "привет"), (1, "Ты бот?"), (0, "Нет.\n\nНет.")]
    for p in (0, 1):
        f = F.participant_features(msgs, p)
        assert len(f) == len(F.FEATURE_NAMES) == 60
        assert np.all(np.isfinite(f))
    assert len(set(F.FEATURE_NAMES)) == 60


def test_interaction_features():
    names = F.FEATURE_NAMES
    msgs = [(0, "как дела"), (1, "как дела"), (0, "ты бот?"), (1, "Нет.\n\nНет."), (1, "Нет.\n\nНет.")]
    f1 = dict(zip(names, F.participant_features(msgs, 1)))
    assert f1["echo_cnt"] == 1  # повторил реплику собеседника
    assert f1["doubled_cnt"] == 2  # "X\n\nX"
    assert f1["self_repeat_share"] > 0 and f1["consecutive_share"] > 0
    assert f1["oth_botwords_cnt"] == 1  # собеседник спросил "бот?"
    f0 = dict(zip(names, F.participant_features(msgs, 0)))
    assert f0["starts_dialog"] == 1 and f1["starts_dialog"] == 0


def test_participant_without_messages():
    f = F.participant_features([(0, "привет")], 1)
    d = dict(zip(F.FEATURE_NAMES, f))
    assert d["log_n_own"] == 0 and d["no_prev"] == 1


def test_dialog_texts():
    own, oth = F.dialog_texts([(0, "a"), (1, "b"), (0, "c")], 0)
    assert own == "a \n c" and oth == "b"

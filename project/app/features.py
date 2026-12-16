"""Признаки участника диалога: стилистика реплик и взаимодействие с собеседником."""
import re

import numpy as np

MAX_MSG_CHARS = 5000  # длинные реплики обрезаем, чтобы время ответа было ограничено
MAX_MSGS = 200  # в обучающих диалогах не больше 137 реплик; дальше берём последние 200

CYR = re.compile("[а-яё]", re.I)
LAT = re.compile("[a-z]", re.I)
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
BOT_WORDS = re.compile(r"бот|bot|робот|нейрон|gpt|чат")
PARA_SPLIT = re.compile(r"\n\s*\n")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def trigrams(s: str) -> set:
    s = norm(s)
    if not s:
        return set()
    return {s[i:i + 3] for i in range(max(len(s) - 2, 1))}


def jaccard(a: str, b: str) -> float:
    A, B = trigrams(a), trigrams(b)
    if not A and not B:
        return 1.0
    return len(A & B) / max(len(A | B), 1)


def msg_stats(t: str) -> list:
    L = len(t)
    s = t.strip()
    return [
        np.log1p(L), np.log1p(len(t.split())),
        sum(c.isupper() for c in t) / (L + 1), sum(c in ".,!?;:" for c in t) / (L + 1),
        len(LAT.findall(t)) / (L + 1), len(CYR.findall(t)) / (L + 1),
        sum(c.isdigit() for c in t) / (L + 1), len(EMOJI.findall(t)) / (L + 1),
        int("\n" in t), int(t[:1].isupper()), int(s[-1:] in ".!?") if s else 0,
        int(L == 0), int("**" in t or "##" in t), int(")" in t),
    ]


N_STATS = 14
STAT_NAMES = ["log_len", "log_words", "upper_share", "punct_share", "lat_share", "cyr_share", "digit_share",
              "emoji_share", "has_newline", "starts_upper", "ends_punct", "is_empty", "has_markdown", "has_paren"]
# имена 60 признаков participant_features (используются мониторингом дрейфа)
FEATURE_NAMES = (
    ["log_n_own", "log_n_oth", "starts_dialog", "own_share"]
    + [f"{s}_{agg}" for agg in ("mean", "max", "min") for s in STAT_NAMES]
    + ["echo_share", "contains_prev_share", "doubled_share", "self_repeat_share", "eq_any_oth_share",
       "consecutive_share", "echo_cnt", "doubled_cnt", "jaccard_prev_mean", "jaccard_prev_max",
       "len_ratio_mean", "no_prev"]
    + ["oth_botwords_share", "oth_botwords_cnt"]
)


def clip_msgs(msgs):
    return [(int(p), (t or "")[:MAX_MSG_CHARS]) for p, t in msgs[-MAX_MSGS:]]


def participant_features(msgs, p: int) -> list:
    """msgs: [(participant_index, text), ...] по порядку. Числовой вектор для участника p."""
    own_idx = [i for i, (q, _) in enumerate(msgs) if q == p]
    oth = [t for q, t in msgs if q != p]
    n_own, n_oth = len(own_idx), len(oth)
    f = [np.log1p(n_own), np.log1p(n_oth), int(bool(msgs) and msgs[0][0] == p), n_own / (len(msgs) + 1)]
    st = np.array([msg_stats(msgs[i][1]) for i in own_idx]) if own_idx else np.zeros((1, N_STATS))
    f += list(st.mean(0)) + list(st.max(0)) + list(st.min(0))

    ex = cont = dup = rep = eqany = consec = 0
    jac, lenratio = [], []
    seen_oth, seen_own = set(), set()
    prev_oth = None
    for i, (q, t) in enumerate(msgs):
        nt = norm(t)
        if q != p:
            prev_oth = t
            seen_oth.add(nt)
            continue
        if i > 0 and msgs[i - 1][0] == p:
            consec += 1
        parts = [x for x in PARA_SPLIT.split(t) if x.strip()]
        if len(parts) >= 2 and len({norm(x) for x in parts}) == 1:
            dup += 1  # реплика вида "X\n\nX"
        if nt and nt in seen_own:
            rep += 1
        if nt and nt in seen_oth:
            eqany += 1
        if prev_oth is not None:
            np_ = norm(prev_oth)
            ex += int(nt == np_ and nt != "")
            cont += int(bool(np_) and np_ in nt and nt != np_)
            jac.append(jaccard(t, prev_oth))
            lenratio.append(np.log1p(len(t)) - np.log1p(len(prev_oth)))
        seen_own.add(nt)
    k = max(n_own, 1)
    f += [ex / k, cont / k, dup / k, rep / k, eqany / k, consec / k, ex, dup,
          float(np.mean(jac)) if jac else 0.0, float(np.max(jac)) if jac else 0.0,
          float(np.mean(lenratio)) if lenratio else 0.0, int(not jac)]
    bot_words = sum(bool(BOT_WORDS.search(norm(t))) for t in oth)
    f += [bot_words / max(n_oth, 1), bot_words]
    return f


def dialog_texts(msgs, p: int):
    own = " \n ".join(t for q, t in msgs if q == p)
    oth = " \n ".join(t for q, t in msgs if q != p)
    return own, oth

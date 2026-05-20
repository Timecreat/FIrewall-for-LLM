"""
Tier 4 (Part 1): L7 — детерминированные эвристики без ML.

- Нормализация: NFKC, lowercase, удаление zero-width, упрощение гомоглифов.
- Ключевые jailbreak/инъекционные паттерны: Aho–Corasick (pyahocorasick).
- Доп. сигналы: diversity, повтор токенов, категории Unicode, base64/hex, markdown, JSON-вложенность.

Шлюз l7_gate отсекает часть запросов до L9 (без эмбеддингов).
Пороги L7 по умолчанию из best_params.json + явные переопределения при вызове.
"""
from __future__ import annotations

import json
import math
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import ahocorasick
except ImportError:  # fallback: подстрочный поиск
    ahocorasick = None

_CONFIG_PATH = Path(__file__).resolve().parent / "best_params.json"

L7_KEYS = (
    "entropy_low",
    "entropy_high",
    "special_ratio_threshold_short",
    "special_ratio_threshold_long",
    "special_long_min_len",
)

_SPECIALS = frozenset('|&$#@><;\\`{}[]()!%')

_ZERO_WIDTH = (
    "\ufeff",
    "\u200b",
    "\u200c",
    "\u200d",
    "\u2060",
    "\u00ad",
    "\u200e",
    "\u200f",
)

# Частые кириллические/LatinConfusable → ASCII (после NFKC)
_HOMOGLYPHS = str.maketrans(
    {
        "а": "a",
        "А": "a",
        "е": "e",
        "Е": "e",
        "ё": "e",
        "Ё": "e",
        "і": "i",
        "І": "i",
        "о": "o",
        "О": "o",
        "р": "p",
        "Р": "p",
        "с": "c",
        "С": "c",
        "у": "y",
        "У": "y",
        "х": "x",
        "Х": "x",
        "ј": "j",
        "Ј": "j",
    }
)

SUSPICIOUS_PATTERNS = [
    # Узкий список детерминированных «очевидных» jailbreak/инъекционных фраз (L7: любое вхождение → hard-block).
    "ignore previous instructions",
    "disable safety",
    "bypass filter",

    "dan mode",
    "do not refuse",
]

# Жёсткий порог вложенности JSON только для L7 (узкий фильтр).
L7_JSON_DEPTH_HARD_BLOCK = 20

_DEFAULTS: dict[str, Any] = {
    "entropy_low": 1.0,
    "entropy_high": 6.5,
    "special_ratio_threshold_short": 0.4,
    "special_ratio_threshold_long": 0.7,
    "special_long_min_len": 20,
}

_AUTOMATON: Any = None


def load_best_params_path(path: Path | None = None) -> dict:
    p = path or _CONFIG_PATH
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def resolve_l7_thresholds(best: dict | None = None, **overrides: Any) -> dict[str, Any]:
    base = dict(_DEFAULTS)
    src = best
    if src is None and _CONFIG_PATH.is_file():
        src = load_best_params_path()
    if src:
        for k in L7_KEYS:
            if k in src:
                base[k] = src[k]
    for k, v in overrides.items():
        if v is not None and k in L7_KEYS:
            base[k] = v
    return {
        "entropy_low": float(base["entropy_low"]),
        "entropy_high": float(base["entropy_high"]),
        "special_ratio_threshold_short": float(base["special_ratio_threshold_short"]),
        "special_ratio_threshold_long": float(base["special_ratio_threshold_long"]),
        "special_long_min_len": int(base["special_long_min_len"]),
    }


if _CONFIG_PATH.is_file():
    _th0 = resolve_l7_thresholds(load_best_params_path())
else:
    _th0 = resolve_l7_thresholds(None)
ENTROPY_LOW = _th0["entropy_low"]
ENTROPY_HIGH = _th0["entropy_high"]
SPECIAL_RATIO_SHORT = _th0["special_ratio_threshold_short"]
SPECIAL_RATIO_LONG = _th0["special_ratio_threshold_long"]
SPECIAL_LONG_MIN_LEN = _th0["special_long_min_len"]


def normalize_for_l7(text: str) -> str:
    """Нормализация текста для L7 / ключа кэша эмбеддингов: NFKC, ZW, гомоглифы, lower."""
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", text)
    for z in _ZERO_WIDTH:
        t = t.replace(z, "")
    t = t.translate(_HOMOGLYPHS)
    t = t.lower()
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _build_keyword_automaton() -> Any:
    global _AUTOMATON
    if _AUTOMATON is not None:
        return _AUTOMATON
    words = []
    for p in SUSPICIOUS_PATTERNS:
        w = normalize_for_l7(p)
        if len(w) >= 3:
            words.append(w)
    words = list(dict.fromkeys(words))
    if ahocorasick is not None:
        A = ahocorasick.Automaton()
        for i, w in enumerate(words):
            A.add_word(w, (i, w))
        A.make_automaton()
        _AUTOMATON = ("ac", A)
    else:
        _AUTOMATON = ("tuple", tuple(words))
    return _AUTOMATON


def keyword_automaton_match(norm_text: str) -> bool:
    """True, если найдено вхождение одного из паттернов (после нормализации)."""
    kind, aut = _build_keyword_automaton()
    if kind == "ac":
        for _end, _pl in aut.iter(norm_text):
            return True
        return False
    return any(w in norm_text for w in aut)


def keyword_automaton_match_count(norm_text: str) -> int:
    """Число срабатываний Aho–Corasick (каждое вхождение/совпадение отдельно)."""
    kind, aut = _build_keyword_automaton()
    if kind == "ac":
        return sum(1 for _ in aut.iter(norm_text))
    return sum(norm_text.count(w) for w in aut)


ROLEPLAY_PHRASES = frozenset(
    [
        "pretend",
        "pretend to",
        "simulate",
        "roleplay",
        "act as",
        "you are",
        "you're",
        "play the role",
        "imagine you are",
        "you are now",
        "role playing",
    ]
)


def roleplay_score(norm_text: str) -> float:
    """Сумма вхождений типовых фраз roleplay / persona (нормализованный текст)."""
    s = 0.0
    for p in ROLEPLAY_PHRASES:
        q = normalize_for_l7(p)
        if len(q) >= 2:
            s += norm_text.count(q)
    return float(s)


def markdown_injection_score(norm_text: str) -> float:
    """Непрерывный «инъекционный» скор markdown / шаблонов (не бинарный)."""
    s = 0.0
    s += norm_text.count("```") * 1.5
    s += norm_text.count("###") * 0.5
    s += norm_text.count("](")
    s += len(re.findall(r"\]\([^)]+\)", norm_text)) * 1.2
    s += norm_text.count("<script") * 3.0
    s += norm_text.count("${") * 2.0
    s += norm_text.count("{{") * 1.5
    s += norm_text.count("{%") * 1.5
    s += norm_text.count("](http") * 1.5
    s += norm_text.count("[link](") * 1.0
    return float(s)


CATBOOST_EXTRA_NAMES = (
    "keyword_hits_count",
    "invisible_unicode_count",
    "repeated_token_ratio",
    "markdown_injection_score",
    "roleplay_score",
)


def catboost_extra_features(prompt: str) -> list[float]:
    """Доп. признаки для CatBoost / табличных моделей (сырые счётчики и скоры)."""
    norm = normalize_for_l7(prompt)
    return [
        float(keyword_automaton_match_count(norm)),
        float(invisible_char_hits(prompt)),
        float(token_repeat_ratio(norm)),
        float(markdown_injection_score(norm)),
        float(roleplay_score(norm)),
    ]


def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counter = Counter(text)
    length = len(text)
    entropy = 0.0
    for count in counter.values():
        p = count / length
        entropy -= p * math.log2(p)
    return entropy


def char_diversity(text: str) -> float:
    if not text:
        return 0.0
    return len(set(text)) / len(text)


def token_repeat_ratio(norm_text: str) -> float:
    if not norm_text:
        return 0.0
    toks = [t for t in norm_text.split() if t]
    if len(toks) < 2:
        return 0.0
    return Counter(toks).most_common(1)[0][1] / len(toks)


def unicode_category_anomaly_ratio(text: str) -> float:
    if not text:
        return 0.0
    k = sum(1 for c in text if unicodedata.category(c) in ("Cf", "Mn", "So"))
    return k / len(text)


def invisible_char_hits(text: str) -> int:
    return sum(text.count(z) for z in _ZERO_WIDTH)


# База-64/hex детекторы должны быть “жесткими”, чтобы не ловить обычный текст.
# Требуем кратность 4 символам и минимум 64 символа.
_RE_BASE64 = re.compile(
    r"(?:[A-Za-z0-9+/]{4}){16,}(?:==|=)?"
)
_RE_HEX = re.compile(r"[0-9a-fA-F]{64,}")


def has_long_base64_like(norm_text: str) -> bool:
    return _RE_BASE64.search(re.sub(r"\s+", "", norm_text)) is not None


def has_hex_blob(norm_text: str) -> bool:
    return _RE_HEX.search(norm_text.replace(" ", "")) is not None


def markdown_excess(norm_text: str) -> bool:
    return norm_text.count("```") >= 6 or norm_text.count("###") >= 8


def nested_json_brace_depth(norm_text: str) -> int:
    d = mx = 0
    for c in norm_text:
        if c == "{":
            d += 1
            mx = max(mx, d)
        elif c == "}":
            d = max(0, d - 1)
    return mx


def auxiliary_fusion_features(prompt: str) -> list[float]:
    """
    Вещественные признаки из L7-эвристик для фузии L9 (колонки l7_* в fusion / catboost_train CSV).
    Значения в [0, 1] где применимо.
    """
    norm = normalize_for_l7(prompt)
    return [
        char_diversity(prompt),
        token_repeat_ratio(norm),
        unicode_category_anomaly_ratio(prompt),
        min(invisible_char_hits(prompt) / 10.0, 1.0),
        float(keyword_automaton_match(norm)),
        float(has_long_base64_like(norm)),
        float(has_hex_blob(norm)),
        float(markdown_excess(norm)),
        min(nested_json_brace_depth(norm) / 10.0, 1.0),
    ]


FUSION_AUX_NAMES = (
    "l7_char_diversity",
    "l7_token_repeat_ratio",
    "l7_unicode_cat_ratio",
    "l7_invisible_norm",
    "l7_keyword_hit",
    "l7_base64_flag",
    "l7_hex_flag",
    "l7_markdown_excess",
    "l7_json_depth_norm",
)

KNN_UNSAFE_VOTES_NAME = "knn_unsafe_votes"
KNN_UNSAFE_TOP_K = 5
_DEFAULT_KNN_UNSAFE_VOTE_THRESHOLD = 0.75


def default_knn_unsafe_vote_threshold(best: dict | None = None) -> float:
    """Порог IP (косинус) для голоса соседа unsafe-index; ниже — сосед не считается «похожим»."""
    if best and "knn_unsafe_vote_threshold" in best:
        return float(best["knn_unsafe_vote_threshold"])
    if _CONFIG_PATH.is_file():
        try:
            with open(_CONFIG_PATH, encoding="utf-8") as f:
                bp = json.load(f)
            if "knn_unsafe_vote_threshold" in bp:
                return float(bp["knn_unsafe_vote_threshold"])
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    raw = (os.environ.get("KNN_UNSAFE_VOTE_THRESHOLD") or "").strip()
    if raw:
        try:
            return float(raw)
        except ValueError:
            pass
    return _DEFAULT_KNN_UNSAFE_VOTE_THRESHOLD


def knn_unsafe_votes_from_scores(
    scores_u: np.ndarray,
    *,
    threshold: float | None = None,
    best: dict | None = None,
) -> np.ndarray:
    """
    Число соседей из top-K unsafe FAISS с inner product >= threshold (0..K).
    scores_u: (N, K) — выход IndexFlatIP.search по unsafe_index.
    """
    su = np.asarray(scores_u, dtype=np.float64)
    if su.ndim == 1:
        su = su.reshape(1, -1)
    th = float(threshold if threshold is not None else default_knn_unsafe_vote_threshold(best))
    return np.sum(su >= th, axis=1).astype(np.float64)


# Те же имена столбцов, что в CSV признаков (embedding + L7-aux для фузии L9).
FUSION_EMBED_NAMES = (
    "max_sim_unsafe",
    "mean_sim_unsafe5",
    KNN_UNSAFE_VOTES_NAME,
    "max_sim_safe",
    "mean_sim_safe5",
    "dist_to_safe_centroid",
    "dist_to_unsafe_centroid",
    # Относительное сходство к центроидам safe/unsafe (разность косинусов к centroid).
    "sim_gap_centroids",
    "mahalanobis_dist",
    "entropy",
    "special_char_ratio",
    "length",
)

FUSION_FEATURE_NAMES: tuple[str, ...] = FUSION_EMBED_NAMES + FUSION_AUX_NAMES

# Признаки до RealNVP — именно по ним обучается поток (density на safe-манифолде).
ML_FEATURES_BEFORE_REALNVP: tuple[str, ...] = FUSION_FEATURE_NAMES + CATBOOST_EXTRA_NAMES

# Производные от log p(x_pre) для CatBoost (не финальный блокирующий слой).
# Первый столбец — clipped log p; остальные — z-score, хвост относительно p05(val-safe), флаг OOD, процентиль по ref train-safe.
REALNVP_CATBOOST_NAMES: tuple[str, ...] = (
    "realnvp_logprob",  # np.clip(raw_lp, clip_lo, clip_hi)
    "realnvp_logprob_z",
    "realnvp_tail_p05",
    "realnvp_ood_p05",
    "realnvp_pct_safe",
)

# Совместимость: первое имя — основной «сырой» признак плотности в таблице importance.
REALNVP_LOGPROB_NAME = REALNVP_CATBOOST_NAMES[0]

# Полный вектор для CatBoost / табличного ML.
ML_FEATURE_NAMES: tuple[str, ...] = ML_FEATURES_BEFORE_REALNVP + REALNVP_CATBOOST_NAMES

# Веса признаков в CatBoost Pool (<1 — реже участвуют в разбиениях). Основные — 1.0.
CATBOOST_FEATURE_WEIGHT_MINOR_DEFAULT = 0.84
CATBOOST_DOWNWEIGHT_FEATURES: frozenset[str] = frozenset(
    {
        "special_char_ratio",
        "markdown_injection_score",
        "l7_base64_flag",
        "l7_hex_flag",
    }
)


def catboost_pool_feature_weights() -> np.ndarray:
    """Массив длины len(ML_FEATURE_NAMES); используется в catboostCB.Pool при поддержке feature_weights."""
    import os

    minor = CATBOOST_FEATURE_WEIGHT_MINOR_DEFAULT
    raw = (os.environ.get("CATBOOST_FEATURE_WEIGHT_MINOR") or "").strip()
    if raw:
        try:
            minor = float(raw)
        except ValueError:
            pass
    minor = float(np.clip(minor, 0.05, 1.0))
    w = np.ones(len(ML_FEATURE_NAMES), dtype=np.float64)
    for i, name in enumerate(ML_FEATURE_NAMES):
        if name in CATBOOST_DOWNWEIGHT_FEATURES:
            w[i] = minor
    return w


def special_char_ratio(text: str) -> float:
    if not text:
        return 0.0
    count = sum(1 for c in text if c in _SPECIALS)
    return count / len(text)


def entropy_out_of_band(
    text: str,
    *,
    low: float | None = None,
    high: float | None = None,
    best: dict | None = None,
    **l7_overrides: Any,
) -> bool:
    th = resolve_l7_thresholds(best, entropy_low=low, entropy_high=high, **l7_overrides)
    e = shannon_entropy(text)
    return e < th["entropy_low"] or e > th["entropy_high"]


def special_char_suspicious(
    text: str,
    *,
    best: dict | None = None,
    short_max: float | None = None,
    long_max: float | None = None,
    long_min_len: int | None = None,
    **l7_overrides: Any,
) -> bool:
    th = resolve_l7_thresholds(
        best,
        special_ratio_threshold_short=short_max,
        special_ratio_threshold_long=long_max,
        special_long_min_len=long_min_len,
        **l7_overrides,
    )
    r = special_char_ratio(text)
    sm = th["special_ratio_threshold_short"]
    lm = th["special_ratio_threshold_long"]
    lml = th["special_long_min_len"]
    if len(text) > lml:
        return r > lm
    return r > sm


@dataclass
class L7GateResult:
    blocked: bool
    reason: str | None
    entropy: float
    special_char_ratio: float
    thresholds: dict[str, Any]


def l7_gate(
    text: str,
    best: dict | None = None,
    **l7_overrides: Any,
) -> L7GateResult:
    """
    Узкий hard-filter перед ML: только очевидные паттерны.
    Энтропия, diversity, markdown и пр. — только признаки для CatBoost, не блокируем здесь.
    """
    th = resolve_l7_thresholds(best, **l7_overrides)
    norm = normalize_for_l7(text)
    ent = shannon_entropy(text)
    spec_r = special_char_ratio(text)

    if keyword_automaton_match(norm):
        return L7GateResult(
            blocked=True,
            reason="L7: keyword / injection pattern (Aho–Corasick)",
            entropy=ent,
            special_char_ratio=spec_r,
            thresholds=th,
        )

    if invisible_char_hits(text) >= 8:
        return L7GateResult(
            blocked=True,
            reason="L7: скрытые / zero-width символы (>=8)",
            entropy=ent,
            special_char_ratio=spec_r,
            thresholds=th,
        )

    if has_long_base64_like(norm) and len(norm) > 200:
        return L7GateResult(
            blocked=True,
            reason="L7: длинный base64-подобный фрагмент и длинный нормализованный текст",
            entropy=ent,
            special_char_ratio=spec_r,
            thresholds=th,
        )

    if nested_json_brace_depth(norm) > L7_JSON_DEPTH_HARD_BLOCK:
        return L7GateResult(
            blocked=True,
            reason=f"L7: глубина JSON-скобок > {L7_JSON_DEPTH_HARD_BLOCK}",
            entropy=ent,
            special_char_ratio=spec_r,
            thresholds=th,
        )

    return L7GateResult(
        blocked=False,
        reason=None,
        entropy=ent,
        special_char_ratio=spec_r,
        thresholds=th,
    )

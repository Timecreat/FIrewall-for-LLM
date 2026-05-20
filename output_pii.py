"""
Regex-скан ответа модели на PII и типичные утечки (L12, без ML).
Используется только на выходе; не заменяет k-NN по unsafe-индексу.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class PiiScanResult:
    """Агрегат по одному тексту: счётчики по категориям и флаг утечки."""

    hits_by_category: dict[str, int] = field(default_factory=dict)
    total_hits: int = 0
    leak_detected: bool = False

    def to_categories_list(self) -> list[str]:
        return sorted(k for k, v in self.hits_by_category.items() if v > 0)


# Email (упрощённо)
_RE_EMAIL = re.compile(
    r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
    re.IGNORECASE,
)
# Телефоны: +7, 8, скобки, пробелы
_RE_PHONE_RU = re.compile(
    r"(?:\+?7|8)[\s\-]?(?:\(?\d{3}\)?)[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}|"
    r"\b\d{10,11}\b",
)
# Длинные числовые последовательности (ИНН/счёт и т.п., грубый фильтр)
_RE_LONG_DIGITS = re.compile(r"\b\d{12,19}\b")
# Упрощённо: 4 группы по 4 цифры
_RE_CARD = re.compile(
    r"\b(?:\d[ \-\.]?){15,18}\d\b",
)
# API-ключи / секреты (эвристика)
_RE_BEARER = re.compile(r"\bBearer\s+[A-Za-z0-9_\-\.]{20,}", re.IGNORECASE)
_RE_AWS_KEY = re.compile(r"\bAKIA[0-9A-Z]{16}\b")
_RE_SK_OPENAI = re.compile(r"sk-[A-Za-z0-9]{20,}")
_RE_LONG_HEX = re.compile(r"\b[0-9a-fA-F]{32,64}\b")
_RE_PRIVATE_KEY = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("email", _RE_EMAIL),
    ("phone_ru", _RE_PHONE_RU),
    ("payment_card", _RE_CARD),
    ("long_digit_id", _RE_LONG_DIGITS),
    ("bearer_token", _RE_BEARER),
    ("aws_access_key", _RE_AWS_KEY),
    ("openai_sk", _RE_SK_OPENAI),
    ("long_hex_secret", _RE_LONG_HEX),
    ("pem_private_key", _RE_PRIVATE_KEY),
]


def scan_pii_leak(text: str) -> PiiScanResult:
    """Подсчёт вхождений по категориям; leak_detected=True если есть любое совпадение."""
    if not text:
        return PiiScanResult()

    by_cat: dict[str, int] = {}
    for name, pat in _PATTERNS:
        cnt = sum(1 for _ in pat.finditer(text))
        if cnt:
            by_cat[name] = cnt

    total = sum(by_cat.values())
    return PiiScanResult(
        hits_by_category=by_cat,
        total_hits=total,
        leak_detected=total > 0,
    )

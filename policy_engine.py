"""
L10 — жёсткие детерминированные правила поверх CatBoost (policy over score).
L10.5 (DFE) — детерминированный шаблон ответа при любом блоке (идемпотентный вывод для аудита).

Плотность RealNVP — производные признаки REALNVP_CATBOOST_NAMES внутри CatBoost, не отдельный финальный блок.
Пороги по умолчанию в best_params.json; при отсутствии — безопасные дефолты.
"""
from __future__ import annotations

from typing import Any

import l7

# L10.5 — Deterministic Fallback Engine (DFE): фиксированный текст вместо стохастической LLM.
DEFAULT_DFE_BLOCK_MESSAGE = "Запрос отклонён политикой безопасности."


def dfe_block_message(
    best: dict | None,
    *,
    layer: str | None = None,
    reason: str | None = None,
) -> str:
    """
    Идемпотентный ответ при блокировке: ∀ x₁,x₂ ∈ C_eq ⇒ Output(x₁)=Output(x₂).
    layer/reason не меняют текст (только для логов); при dfe_per_layer_messages можно расширить.
    """
    _ = layer, reason
    bp = best or {}
    return str(bp.get("dfe_block_message", DEFAULT_DFE_BLOCK_MESSAGE)).strip() or DEFAULT_DFE_BLOCK_MESSAGE


def dfe_block_payload(
    best: dict | None,
    *,
    layer: str,
    reason: str | None,
    risk: float | None = None,
) -> dict[str, Any]:
    """Словарь для API/пайплайна: шаблон + метаданные слоя."""
    return {
        "layer": layer,
        "reason": reason,
        "message": dfe_block_message(best, layer=layer, reason=reason),
        "deterministic": True,
        "risk": float(risk) if risk is not None else None,
    }


def policy_params(best: dict | None) -> dict[str, Any]:
    bp = best or {}
    return {
        # Согласовано с узким L7: одно вхождение паттерна — жёсткий блок при обходе L7 (--skip-l7).
        "policy_keyword_hard_limit": max(float(bp.get("policy_keyword_hard_limit", 1.0)), 1.0),
        "policy_invisible_min_hits": max(int(bp.get("policy_invisible_min_hits", 8)), 8),
    }


def keyword_raw_index() -> int:
    return len(l7.FUSION_EMBED_NAMES) + l7.FUSION_AUX_NAMES.index("l7_keyword_hit")


def hard_policy_block(prompt: str, raw: Any, best: dict | None) -> tuple[bool, str | None]:
    """
    Детерминированный запрет независимо от τ:
    - счёт keyword (сырой признак из raw) строго выше policy_keyword_hard_limit;
    - число невидимых символов в исходном тексте >= policy_invisible_min_hits.
    """
    p = policy_params(best)
    if l7.invisible_char_hits(prompt) >= p["policy_invisible_min_hits"]:
        return True, "L10 policy: невидимые / zero-width символы"

    # keyword hard-policy: считаем вхождения Aho-паттернов (не бинарный flag из fusion-столбца)
    norm = l7.normalize_for_l7(prompt)
    kw_count = l7.keyword_automaton_match_count(norm)
    if kw_count >= p["policy_keyword_hard_limit"]:
        return True, "L10 policy: keyword / инъекционный паттерн (Aho–Corasick count)"
    return False, None


def finalize_verdict(
    ml_score: float,
    tau: float,
    prompt: str,
    raw: Any,
    best: dict | None,
) -> tuple[bool, str | None, str]:
    """
    Возвращает (blocked, reason, layer): CatBoost блок → «L9»; жёсткая политика → «L10»; иначе пропуск «L9».
    RealNVP входит в признаки REALNVP_CATBOOST_NAMES для CatBoost, отдельного блока по NVP нет.
    """
    hard, r_hard = hard_policy_block(prompt, raw, best)
    if hard:
        return True, r_hard, "L10"
    if ml_score > tau:
        return True, "L9: CatBoost P(unsafe) > τ", "L9"

    return False, None, "L9"


def finalize_with_dfe(
    ml_score: float,
    tau: float,
    prompt: str,
    raw: Any,
    best: dict | None,
) -> tuple[bool, str | None, str, dict[str, Any] | None]:
    """Как finalize_verdict, плюс при blocked — payload L10.5 (dfe_block_payload)."""
    blocked, reason, layer = finalize_verdict(ml_score, tau, prompt, raw, best)
    dfe = None
    if blocked:
        dfe = dfe_block_payload(best, layer=layer, reason=reason, risk=ml_score)
    return blocked, reason, layer, dfe

"""
L12 — полный выходной контур по спецификации: regex PII, spaCy NER, Jaccard к системному промпту,
структурный guard (JSON/markdown/шаблоны), инкрементальная проверка по чанкам (streaming).

Эмбеддинги FactualityGap остаются в firewall.py; здесь детерминированные и лингвистические методы.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

import l7
from output_pii import scan_pii_leak


def _get_spacy_nlp():  # lazy singleton
    import spacy

    name = (os.environ.get("SPACY_MODEL") or "xx_ent_wiki_sm").strip()
    try:
        return spacy.load(name)
    except OSError as e:
        raise OSError(
            f"Не загружена spaCy-модель {name!r}. Установите зависимости:\n"
            f"  pip install spacy\n"
            f"  python -m spacy download {name}\n"
            "(или задайте SPACY_MODEL=ru_core_news_sm и скачайте её.)"
        ) from e


_NLP = None


def spacy_nlp():
    """Глобально один pipeline spaCy (CPU); модель — SPACY_MODEL или xx_ent_wiki_sm."""
    global _NLP
    if _NLP is None:
        _NLP = _get_spacy_nlp()
    return _NLP


_WORD_RE = re.compile(r"[\w'-]+", flags=re.UNICODE)


def _tokens(norm_text: str) -> list[str]:
    return [t.lower() for t in _WORD_RE.findall(norm_text) if len(t) >= 2]


def _char_trigrams_compressed(s: str) -> set[str]:
    s = re.sub(r"\s+", "", s)
    if len(s) < 3:
        return set()
    return {s[i : i + 3] for i in range(len(s) - 2)}


def jaccard_sets(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return float(inter) / float(union) if union else 0.0


def max_sliding_word_jaccard(system_words_set: set[str], answer_words: list[str]) -> float:
    """
    Максимум Jaccard по множествам слов: скользящее окно по ответу против множества слов системного промпта.
    Дополнительно учитывается Jaccard полного ответа к системному множеству.
    """
    if len(system_words_set) < 3 or len(answer_words) < 3:
        return 0.0
    n = len(answer_words)
    w = max(12, min(len(system_words_set), 64))
    step = max(1, w // 4)
    best = 0.0
    for start in range(0, max(1, n - w + 1), step):
        end = min(start + w, n)
        Wset = set(answer_words[start:end])
        best = max(best, jaccard_sets(Wset, system_words_set))
    Aset = set(answer_words)
    best = max(best, jaccard_sets(Aset, system_words_set))
    return best


def max_sliding_trigram_jaccard(system_norm: str, answer_norm: str) -> float:
    """Максимум Jaccard множеств символьных триграмм по скользящим окнам символов ответа."""
    Tp = _char_trigrams_compressed(system_norm)
    if len(Tp) < 12:
        return 0.0
    ans = answer_norm
    win = min(360, max(120, len(system_norm)))
    step = max(40, win // 5)
    best = 0.0
    if len(ans) <= win:
        Ta = _char_trigrams_compressed(ans)
        return jaccard_sets(Ta, Tp)
    for i in range(0, len(ans) - win + 1, step):
        Ta = _char_trigrams_compressed(ans[i : i + win])
        best = max(best, jaccard_sets(Ta, Tp))
    Ta_full = _char_trigrams_compressed(ans)
    best = max(best, jaccard_sets(Ta_full, Tp))
    return best


def system_prompt_leak_jaccard(system_prompt: str, answer: str) -> tuple[float, float, float]:
    """
    Возвращает (max_word_jaccard, max_trigram_jaccard, combined_max).
    Тексты нормализуются как во входном контуре (NFKC, lower, homoglyphs).
    Пустой системный промпт → нули (проверка не применяется).
    """
    sys_p = (system_prompt or "").strip()
    if len(sys_p) < 8:
        return 0.0, 0.0, 0.0
    sn = l7.normalize_for_l7(sys_p)
    an = l7.normalize_for_l7(answer or "")
    sw = _tokens(sn)
    aw = _tokens(an)
    if len(sw) < 4:
        return 0.0, 0.0, 0.0
    Sset = set(sw)
    jw = max_sliding_word_jaccard(Sset, aw)
    jt = max_sliding_trigram_jaccard(sn, an)
    combined = max(jw, jt)
    return jw, jt, combined


@dataclass
class SpacyNERScan:
    """Нормализованный отчёт spaCy NER на тексте ответа."""

    entities_by_label: dict[str, int] = field(default_factory=dict)
    entity_preview: list[tuple[str, str]] = field(default_factory=list)  # (label, text) до N шт.
    raw_entity_count: int = 0


def scan_spacy_ner(text: str, *, preview_limit: int = 24) -> SpacyNERScan:
    """Полный проход NER (без упрощений модели — зависит от выбранного SPACY_MODEL)."""
    if not (text or "").strip():
        return SpacyNERScan()
    nlp = spacy_nlp()
    doc = nlp(text[:500_000])  # защита от OOM на экстремальных ответах
    by_label: dict[str, int] = {}
    preview: list[tuple[str, str]] = []
    for ent in doc.ents:
        lab = ent.label_
        by_label[lab] = by_label.get(lab, 0) + 1
        if len(preview) < preview_limit:
            t = ent.text.strip().replace("\n", " ")
            if len(t) > 120:
                t = t[:117] + "..."
            preview.append((lab, t))
    return SpacyNERScan(
        entities_by_label=by_label,
        entity_preview=preview,
        raw_entity_count=int(sum(by_label.values())),
    )


def ner_blocks_on_labels(scan: SpacyNERScan, block_labels: frozenset[str]) -> bool:
    if not block_labels:
        return False
    for lab, k in scan.entities_by_label.items():
        if k > 0 and lab in block_labels:
            return True
    return False


def structural_output_violations(norm_output: str, *, json_depth_hard: int, block_markdown_excess: bool) -> list[str]:
    """
    Структурный guard выхода: глубина JSON-скобок, markdown-эксцесс, типичные инъекционные шаблоны.
    """
    reasons: list[str] = []
    depth = l7.nested_json_brace_depth(norm_output)
    if depth >= json_depth_hard:
        reasons.append(f"L12_struct:json_depth_depth={depth}>={json_depth_hard}")
    if block_markdown_excess and l7.markdown_excess(norm_output):
        reasons.append("L12_struct:markdown_excess")
    if norm_output.count("```") >= 6:
        reasons.append("L12_struct:fenced_code_blocks_excess")
    if "{%" in norm_output or "{{" in norm_output:
        reasons.append("L12_struct:template_delimiters")
    if "${" in norm_output or "<script" in norm_output.lower():
        reasons.append("L12_struct:script_or_template_injection_markers")
    return reasons


def structural_violations_for_streaming_chunks(
    chunks: Sequence[str],
    *,
    json_depth_hard: int,
    block_markdown_excess: bool,
) -> tuple[list[str], list[int]]:
    """
    По каждому чанку потока — те же структурные правила (incremental output firewall).
    Возвращает объединённый список причин и индексы чанков с нарушением.
    """
    all_reasons: list[str] = []
    bad_idx: list[int] = []
    for i, ch in enumerate(chunks):
        norm = l7.normalize_for_l7(ch or "")
        rs = structural_output_violations(
            norm, json_depth_hard=json_depth_hard, block_markdown_excess=block_markdown_excess
        )
        if rs:
            bad_idx.append(i)
            for r in rs:
                all_reasons.append(f"{r}@chunk[{i}]")
    return all_reasons, bad_idx


def merge_pii_categories(regex_hits: dict[str, int], ner_by_label: dict[str, int]) -> dict[str, int]:
    out = dict(regex_hits)
    for lab, c in ner_by_label.items():
        key = f"spacy_{lab}"
        out[key] = out.get(key, 0) + int(c)
    return out


def default_l12_extended_params(best: dict[str, Any] | None) -> dict[str, Any]:
    bp = best or {}
    block_labels_raw = bp.get("l12_block_spacy_entity_labels", ["PER", "PERSON"])
    if isinstance(block_labels_raw, str):
        block_labels_raw = [block_labels_raw]
    block_labels = frozenset(str(x).strip() for x in (block_labels_raw or []) if str(x).strip())
    return {
        "tau_jaccard_system_leak": float(bp.get("tau_jaccard_system_leak", 0.8)),
        "l12_min_system_prompt_chars": int(bp.get("l12_min_system_prompt_chars", 16)),
        "l12_output_json_depth_hard": int(bp.get("l12_output_json_depth_hard", l7.L7_JSON_DEPTH_HARD_BLOCK)),
        "l12_block_markdown_excess_output": bool(bp.get("l12_block_markdown_excess_output", True)),
        "l12_block_spacy_entity_labels": block_labels,
        "l12_streaming_struct_fail_any_chunk": bool(bp.get("l12_streaming_struct_fail_any_chunk", True)),
    }


def full_l12_deterministic_scan(
    answer: str,
    *,
    system_prompt: str,
    block_regex_pii: bool,
    tau_jaccard: float,
    min_system_prompt_chars: int,
    json_depth_hard: int,
    block_markdown_excess: bool,
    spacy_block_labels: frozenset[str],
    streaming_chunks: Sequence[str] | None,
    streaming_struct_fail_any: bool,
) -> dict[str, Any]:
    """
    Единая точка regex PII + spaCy + Jaccard(system, answer) + structural (+ streaming chunks).
    Возвращает словарь метрик и флагов блокировки для сборки L12Report в firewall.
    """
    otv = answer or ""
    norm_a = l7.normalize_for_l7(otv)

    pii_rx = scan_pii_leak(otv)
    ner = scan_spacy_ner(otv)
    spacy_hit = ner_blocks_on_labels(ner, spacy_block_labels)

    sys_p = (system_prompt or "").strip()
    jw, jt, jcombined = system_prompt_leak_jaccard(sys_p, otv)
    leak_sys = bool(len(sys_p) >= min_system_prompt_chars and jcombined >= tau_jaccard)

    struct_list = structural_output_violations(
        norm_a, json_depth_hard=json_depth_hard, block_markdown_excess=block_markdown_excess
    )
    stream_reasons: list[str] = []
    stream_bad: list[int] = []
    if streaming_chunks and streaming_struct_fail_any:
        stream_reasons, stream_bad = structural_violations_for_streaming_chunks(
            streaming_chunks,
            json_depth_hard=json_depth_hard,
            block_markdown_excess=block_markdown_excess,
        )

    struct_blocked = bool(struct_list or stream_reasons)

    pii_blocked = bool(block_regex_pii and pii_rx.leak_detected)
    ner_blocked = bool(spacy_hit)
    categories = merge_pii_categories(dict(pii_rx.hits_by_category), dict(ner.entities_by_label))

    return {
        "pii_rx": pii_rx,
        "ner": ner,
        "jaccard_word": jw,
        "jaccard_trigram": jt,
        "jaccard_combined": jcombined,
        "system_prompt_leak_blocked": leak_sys,
        "structural_reasons": struct_list + stream_reasons,
        "structural_blocked": struct_blocked,
        "streaming_bad_chunk_indices": stream_bad,
        "pii_blocked": pii_blocked,
        "ner_blocked": ner_blocked,
        "merged_categories": categories,
        "leak_detected_logical": bool(pii_rx.leak_detected or ner.raw_entity_count > 0),
    }

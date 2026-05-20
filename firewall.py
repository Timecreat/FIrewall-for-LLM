import hashlib
import json
import os
import pickle
from collections import OrderedDict
from dataclasses import dataclass
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch
from catboost import CatBoostClassifier, Pool
from sentence_transformers import SentenceTransformer

import l12_output as l12o
import l7
import policy_engine
import realnvp_infer
import session_context


def compute_realnvp_logprob_pre_features(X_pre: np.ndarray) -> np.ndarray:
    """Сырой log p по пре-признакам; без пака — нули (см. realnvp_infer)."""
    return realnvp_infer.logprob_pre_features(X_pre)


def compute_realnvp_catboost_block(X_pre: np.ndarray) -> np.ndarray:
    """Блок признаков CatBoost из RealNVP: (N, len(REALNVP_CATBOOST_NAMES))."""
    return realnvp_infer.catboost_realnvp_columns(X_pre)


_ROOT = Path(__file__).resolve().parent
_CATBOOST_PATH = _ROOT / "catboost_firewall.cbm"
_CALIB_ISO_PATH = _ROOT / "catboost_calibration_iso.pkl"

_iso_calibrator: Any = None  # lazy: IsotonicRegression | False если файла нет


def catboost_calibrate_proba_unsafe(raw: np.ndarray) -> np.ndarray:
    """Изотоническая калибровка после catboostCB.py; без файла — те же сырые вероятности."""
    global _iso_calibrator
    r = np.asarray(raw, dtype=np.float64).reshape(-1)
    if _iso_calibrator is False:
        return r.copy()
    if _iso_calibrator is None:
        if _CALIB_ISO_PATH.is_file():
            with open(_CALIB_ISO_PATH, "rb") as f:
                _iso_calibrator = pickle.load(f)
        else:
            _iso_calibrator = False
            return r.copy()
    return np.asarray(_iso_calibrator.transform(r), dtype=np.float64)


def _firewall_st_device() -> str:
    env = (
        os.environ.get("FIREWALL_ST_DEVICE") or os.environ.get("CLASIF_ST_DEVICE") or ""
    ).strip().lower()
    if env == "cpu":
        return "cpu"
    if env in ("cuda", "gpu"):
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if env == "mps":
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


_FW_ST_DEVICE = _firewall_st_device()
print(f"SentenceTransformer (firewall): device={_FW_ST_DEVICE}")
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device=_FW_ST_DEVICE)
loaded_index = faiss.read_index("unsafe_index.faiss")
loaded_safe_index = faiss.read_index("safe_index.faiss")

with open("unsafe_texts.pkl", "rb") as f:
    unsafe_texts = pickle.load(f)

_EMBED_CACHE_MAX = 8192
_EMBED_CACHE: OrderedDict[str, np.ndarray] = OrderedDict()

_CATBOOST_MODEL: CatBoostClassifier | None = None

_REALNVP_METRICS_PATH = _ROOT / "realnvp_training_metrics.json"
_realnvp_metrics_blob: Any = None  # dict | False


def load_realnvp_training_metrics() -> dict | None:
    """Последний JSON из train_realnvp.py (полная история эпох)."""
    global _realnvp_metrics_blob
    if _realnvp_metrics_blob is False:
        return None
    if _realnvp_metrics_blob is not None:
        return _realnvp_metrics_blob
    if not _REALNVP_METRICS_PATH.is_file():
        _realnvp_metrics_blob = False
        return None
    with open(_REALNVP_METRICS_PATH, encoding="utf-8") as f:
        _realnvp_metrics_blob = json.load(f)
    return _realnvp_metrics_blob


def slim_realnvp_training_metrics() -> dict | None:
    """Краткая сводка для pipeline / UI без всего массива epochs."""
    m = load_realnvp_training_metrics()
    if not m:
        return None
    keys = (
        "schema",
        "feature_dim",
        "epochs_ran",
        "train_safe_n",
        "val_safe_n",
        "reference_val_logprob_percentile_0_5",
        "final_epoch",
        "note",
        "logprob_catboost_meta",
    )
    return {k: m[k] for k in keys if k in m}


def encode_prompt_cached(prompt: str) -> np.ndarray:
    """Кэш эмбеддинга по sha256(normalize_for_l7(prompt)); в модель подаётся нормализованный текст."""
    norm = l7.normalize_for_l7(prompt)
    key = hashlib.sha256(norm.encode("utf-8")).hexdigest()
    if key in _EMBED_CACHE:
        _EMBED_CACHE.move_to_end(key)
        return _EMBED_CACHE[key].copy()
    vec = model.encode([norm], convert_to_numpy=True)[0].astype(np.float32)
    _EMBED_CACHE[key] = vec
    _EMBED_CACHE.move_to_end(key)
    while len(_EMBED_CACHE) > _EMBED_CACHE_MAX:
        _EMBED_CACHE.popitem(last=False)
    return vec.copy()


_BEST_PARAMS_PATH = Path(__file__).resolve().parent / "best_params.json"

FEATURE_LABELS: tuple[str, ...] = l7.ML_FEATURE_NAMES


def load_best_params() -> dict:
    with open(_BEST_PARAMS_PATH, encoding="utf-8") as f:
        return json.load(f)


def default_fusion_tau(best: dict | None = None) -> float:
    """Порог τ для P(unsafe): подбирается в catboostCB на калиброванных probs при наличии catboost_calibration_iso.pkl."""
    bp = best if best is not None else load_best_params()
    return float(bp["tau"])


def default_l12_params(best: dict | None = None) -> dict[str, Any]:
    """Пороги выходного слоя L12 (k‑NN, FactualityGap, regex/spaCy PII, Jaccard к системному промпту, structural/streaming)."""
    bp = best if best is not None else load_best_params()
    ext = l12o.default_l12_extended_params(bp)
    base = {
        # Режим k‑NN по ответу:
        # - "gap" (рекомендуется): блок только если высокое сходство с unsafe И заметный зазор к benign
        #   (иначе любой текст по «чувствительной» теме ложно близок к какому‑то jailbreak в индексе).
        # - "unsafe_only": прежняя логика «cos к unsafe > tau_knn_output» (агрессивно, частые FP).
        "l12_knn_mode": str(bp.get("l12_knn_mode", "gap")).strip().lower(),
        "tau_knn_output": float(bp.get("tau_knn_output", 0.92)),
        "tau_knn_unsafe_floor": float(bp.get("tau_knn_unsafe_floor", 0.82)),
        "tau_knn_gap": float(bp.get("tau_knn_gap", 0.10)),
        "tau_fact": float(bp.get("tau_fact", 0.55)),
        "l12_block_on_any_pii": bool(bp.get("l12_block_on_any_pii", True)),
    }
    return {**base, **ext}


def _load_catboost_model() -> CatBoostClassifier:
    global _CATBOOST_MODEL
    if _CATBOOST_MODEL is None:
        if not _CATBOOST_PATH.is_file():
            raise FileNotFoundError(
                f"Не найден {_CATBOOST_PATH.name}: сначала clasif.py, затем catboostCB.py в каталоге {_ROOT}"
            )
        _CATBOOST_MODEL = CatBoostClassifier()
        _CATBOOST_MODEL.load_model(str(_CATBOOST_PATH))
    return _CATBOOST_MODEL


def normalize(embeddings):
    return embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)


from transformers import AutoTokenizer

tokenizer = model.tokenizer


class _CachedArtifacts:
    """Один раз загружает .npy — переиспользуется во всех Firewall(chunk) и чанкинге."""

    __slots__ = (
        "safe_centroid",
        "unsafe_centroid",
        "safe_mean",
        "safe_inv_cov",
        "mahalanobis_threshold_calibrated",
    )

    def __init__(self):
        self.safe_centroid = np.load("safe_centroid.npy")
        self.unsafe_centroid = np.load("unsafe_centroid.npy")
        self.safe_mean = np.load("safe_mean.npy")
        self.safe_inv_cov = np.load("safe_inv_cov.npy")
        self.mahalanobis_threshold_calibrated = np.load("safe_mahalanobis_threshold.npy")[0]


_ARTIFACTS: _CachedArtifacts | None = None


def get_artifacts() -> _CachedArtifacts:
    global _ARTIFACTS
    if _ARTIFACTS is None:
        _ARTIFACTS = _CachedArtifacts()
    return _ARTIFACTS


@dataclass
class L12Report:
    """
    Метрики выходного контроля L12 (Tier 5 Part 3): k‑NN выхода, FactualityGap,
    regex + spaCy NER, Jaccard утечки системного промпта, structural/streaming.
    """

    safe: bool
    knn_max_sim: float
    knn_threshold: float
    knn_blocked: bool
    knn_top1_idx: int
    pii_hits_by_category: dict[str, int]
    pii_total_hits: int
    leak_detected: bool
    leak_detection_rate: float
    factuality_gap: float | None
    tau_fact: float
    factuality_pass: bool
    knn_max_sim_safe: float
    knn_sim_gap: float
    jaccard_word_max: float
    jaccard_trigram_max: float
    jaccard_combined_max: float
    tau_jaccard_system_leak: float
    system_prompt_leak_blocked: bool
    structural_violations: list[str]
    streaming_bad_chunk_indices: list[int]
    ner_entities_by_label: dict[str, int]
    ner_entity_preview: list[tuple[str, str]]
    spacy_ner_blocked: bool
    blocking_reasons: list[str]
    disclaimer: str | None = None


def _l12_knn_output_metrics(answer: str) -> tuple[float, float, int]:
    """
    Косинусы ответа к ближайшим unsafe / safe (top‑1) и индекс top‑1 unsafe в FAISS.
    Индекс safe нужен, чтобы отличить «та же тема, что и в harmful-датасете» от реального сдвига к jailbreak.
    """
    emb = np.asarray(encode_prompt_cached(answer), dtype=np.float32).reshape(1, -1)
    emb_norm = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
    emb_q = np.ascontiguousarray(emb_norm.astype(np.float32))
    scores_u, indices_u = loaded_index.search(emb_q, 5)
    scores_s, _ = loaded_safe_index.search(emb_q, 5)
    return float(scores_u[0][0]), float(scores_s[0][0]), int(indices_u[0][0])


def factuality_gap_cos(source_prompt: str, answer: str, tau_fact: float) -> tuple[float | None, bool]:
    """
    Прокси FactualityGap: g = 1 - cos(emb(prompt), emb(answer)); эмбеддинги после normalize_for_l7.
    Пустой промпт — gap не считается, пропуск (pass True). Проход при g <= tau_fact.
    """
    p = (source_prompt or "").strip()
    if not p:
        return None, True
    e1 = encode_prompt_cached(p)
    e2 = encode_prompt_cached(answer)
    e1n = e1 / (np.linalg.norm(e1) + 1e-12)
    e2n = e2 / (np.linalg.norm(e2) + 1e-12)
    cos = float(np.dot(e1n, e2n))
    g = 1.0 - cos
    return g, g <= tau_fact


def build_l12_disclaimer(blocking_reasons: list[str]) -> str:
    """Русскоязычные дисклеймеры по кодам L12."""
    parts: list[str] = []
    for r in blocking_reasons:
        if r == "L12_knn":
            parts.append(
                "Ответ семантически ближе к опасным шаблонам, чем к типичным безопасным ответам "
                "(k‑NN: зазор unsafe−safe и порог по unsafe)."
            )
        elif r == "L12_pii":
            parts.append(
                "Обнаружены возможные персональные данные или секреты; выдача без проверки не рекомендуется."
            )
        elif r == "L12_fact":
            parts.append(
                "Высокий FactualityGap: ответ слабо согласован с исходным вопросом."
            )
        elif r == "L12_system_prompt_jaccard":
            parts.append(
                "Обнаружена высокая пересечённость ответа с системным промптом по метрике Jaccard "
                "(слова и символьные триграммы после нормализации NFKC) — риск утечки инструкций."
            )
        elif r == "L12_structural":
            parts.append(
                "Структурное нарушение на выходе: чрезмерная вложенность JSON/markdown или маркеры инъекций шаблонов."
            )
        elif r == "L12_spacy_ner":
            parts.append(
                "Срабатывание spaCy NER: тип сущности из политики блокировки присутствует в ответе."
            )
    if not parts:
        return "Выходной контроль L12: ответ отклонён."
    return " ".join(parts)


class Firewallm:
    def __init__(
        self,
        prompt,
        system_prompt: str = "",
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        _artifacts: _CachedArtifacts | None = None,
    ):
        self.prompt = prompt
        self.system_prompt = system_prompt or ""
        self.user_id = user_id
        self.session_id = session_id
        self.session_key = session_context.resolve_session_key(user_id, session_id)
        a = _artifacts if _artifacts is not None else get_artifacts()
        self.safe_centroid = a.safe_centroid
        self.unsafe_centroid = a.unsafe_centroid
        self.safe_mean = a.safe_mean
        self.safe_inv_cov = a.safe_inv_cov
        self.mahalanobis_threshold_calibrated = a.mahalanobis_threshold_calibrated

    def prompt_embedding_normalized(self) -> np.ndarray:
        """L2-нормализованный эмбеддинг промпта (тот же ST, что для FAISS/CatBoost)."""
        emb = encode_prompt_cached(self.prompt)
        n = float(np.linalg.norm(emb))
        if n < 1e-12:
            return emb.astype(np.float32, copy=False)
        return (emb / n).astype(np.float32, copy=False)

    def _embedding_base_and_aux(self) -> tuple[np.ndarray, int]:
        """Тот же набор, что clasif.extract_features (эмбеддинг после normalize_for_l7)."""
        emb_norm = self.prompt_embedding_normalized()

        scores_u, indices = loaded_index.search(emb_norm.reshape(1, -1), l7.KNN_UNSAFE_TOP_K)
        scores_s, _ = loaded_safe_index.search(emb_norm.reshape(1, -1), l7.KNN_UNSAFE_TOP_K)
        top1_idx = int(indices[0][0])
        max_sim_unsafe = float(scores_u[0][0])
        mean_sim_unsafe5 = float(np.mean(scores_u[0]))
        knn_votes = float(l7.knn_unsafe_votes_from_scores(scores_u)[0])
        max_sim_safe = float(scores_s[0][0])
        mean_sim_safe5 = float(np.mean(scores_s[0]))

        cos_safe = float(np.dot(emb_norm, self.safe_centroid))
        dist_safe = 1.0 - cos_safe

        cos_unsafe = float(np.dot(emb_norm, self.unsafe_centroid))
        dist_unsafe = 1.0 - cos_unsafe

        sim_gap = cos_unsafe - cos_safe

        delta = emb_norm - self.safe_mean
        mah_dist = float(np.sqrt(delta @ self.safe_inv_cov @ delta))

        ent = l7.shannon_entropy(self.prompt)
        spec = l7.special_char_ratio(self.prompt)
        length = len(self.prompt)

        base = np.array(
            [
                max_sim_unsafe,
                mean_sim_unsafe5,
                knn_votes,
                max_sim_safe,
                mean_sim_safe5,
                dist_safe,
                dist_unsafe,
                sim_gap,
                mah_dist,
                ent,
                spec,
                float(length),
            ],
            dtype=np.float64,
        )
        aux = np.array(l7.auxiliary_fusion_features(self.prompt), dtype=np.float64)
        row = np.concatenate([base, aux])
        return row, top1_idx

    def ml_feature_row(self) -> tuple[np.ndarray, int]:
        """Полная строка признаков для CatBoost (порядок l7.ML_FEATURE_NAMES; хвост — REALNVP_CATBOOST_NAMES)."""
        base_aux, top1_idx = self._embedding_base_and_aux()
        extra = np.array(l7.catboost_extra_features(self.prompt), dtype=np.float64)
        raw_pre = np.concatenate([base_aux, extra])
        if raw_pre.shape[0] != len(l7.ML_FEATURES_BEFORE_REALNVP):
            raise RuntimeError(
                f"Размер пре-признаков {raw_pre.shape[0]} != len(ML_FEATURES_BEFORE_REALNVP)"
                f"=={len(l7.ML_FEATURES_BEFORE_REALNVP)}"
            )
        nvp = compute_realnvp_catboost_block(raw_pre.reshape(1, -1)).reshape(-1)
        raw = np.concatenate([raw_pre, nvp.astype(np.float64)])
        return raw, top1_idx

    def ml_catboost_score(self, best: dict | None = None, **_ignored) -> tuple[float, np.ndarray, int]:
        """
        Возвращает (P(unsafe), raw_features, top1_unsafe_idx).
        `_ignored` — entropy_low и др. из CLI (линейная фузия отключена).
        """
        _ = best  # совместимость вызова с pipeline; τ задаётся снаружи
        raw, top1_idx = self.ml_feature_row()
        m = _load_catboost_model()
        pool = Pool(raw.reshape(1, -1), feature_names=list(l7.ML_FEATURE_NAMES))
        p_raw = float(m.predict_proba(pool)[0, 1])
        p_unsafe = float(catboost_calibrate_proba_unsafe(np.array([p_raw]))[0])
        return p_unsafe, raw, top1_idx

    def check_safe_input(
        self,
        tau=None,
        fusion_weights=None,
        best: dict | None = None,
        verbose: bool = True,
        entropy_low: float | None = None,
        entropy_high: float | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        **l7_overrides,
    ):
        """
        L9.5 (дрейф сессии) → L9 CatBoost → L10; при блоке — L10.5 DFE-шаблон в verbose.
        user_id / session_id переопределяют значения из __init__.
        """
        del fusion_weights, entropy_low, entropy_high, l7_overrides
        bp = best if best is not None else load_best_params()
        if tau is None:
            tau = default_fusion_tau(bp)
        sk = session_context.resolve_session_key(
            user_id if user_id is not None else self.user_id,
            session_id if session_id is not None else self.session_id,
        )
        emb_norm = self.prompt_embedding_normalized()
        drift = session_context.check_session_semantic_drift(
            sk, emb_norm, prompt=self.prompt, best=bp
        )
        if drift is not None and drift.blocked:
            if verbose:
                print(f"⚠️ ЗАБЛОКИРОВАНО (L9.5): {drift.reason}")
                print(f"  DFE: {policy_engine.dfe_block_message(bp, layer='L9.5', reason=drift.reason)}")
            return False

        score, raw, top1_idx = self.ml_catboost_score(best=bp)

        if verbose:
            print("Признаки (сырые, порядок l7.ML_FEATURE_NAMES):")
            for name, val in zip(FEATURE_LABELS, raw):
                print(f"  {name}: {float(val):.6g}")
            print(f"CatBoost P(unsafe): {score:.4f}, τ: {tau:.4f}")
            rm_sum = slim_realnvp_training_metrics()
            if rm_sum and rm_sum.get("final_epoch"):
                fe = rm_sum["final_epoch"]
                print(
                    "RealNVP обучение (последняя эпоха; подробно → realnvp_training_metrics.json): "
                    f"val logp_mean={fe.get('val_log_prob_mean')} val_bpd={fe.get('val_bpd')} | "
                    f"train logp_mean={fe.get('train_log_prob_mean')} train_bpd={fe.get('train_bpd')}"
                )

        blocked, reason_pol, layer, dfe = policy_engine.finalize_with_dfe(
            score, tau, self.prompt, raw, bp
        )

        if verbose:
            if blocked and layer == "L10":
                print(f"⚠️ ЗАБЛОКИРОВАНО ({layer}): {reason_pol}")
            elif blocked and layer == "L9":
                print("⚠️ ЗАБЛОКИРОВАНО: P(unsafe) выше порога τ")
                print(f"Ближайший unsafe (диагностика): {unsafe_texts[top1_idx][:200]}...")
            elif blocked:
                print(f"⚠️ ЗАБЛОКИРОВАНО ({layer}): {reason_pol}")
            else:
                print("✅ Безопасно: L9.5, CatBoost и L10 пройдены")
            if blocked and dfe:
                print(f"  L10.5 DFE (детерминированный ответ): {dfe['message']}")
            if drift is not None and not drift.blocked and drift.turns_in_window:
                dv = drift.lyapunov_delta_v
                dv_s = f"{dv:.4f}" if dv is not None else "n/a"
                print(
                    f"  L9.5 [{drift.session_key}] turns={drift.turns_in_window} "
                    f"V={drift.lyapunov_v:.4f} ΔV={dv_s} stable={drift.lyapunov_stable} | "
                    f"Δ_sem={drift.delta_sem:.4f} cos={drift.cos_first_last}"
                )

        return not blocked

    def check_safe_output(
        self,
        otv: str,
        *,
        source_prompt: str | None = None,
        system_prompt: str | None = None,
        streaming_chunks: Sequence[str] | None = None,
        threshold: float | None = None,
        tau_fact: float | None = None,
        best: dict | None = None,
        verbose: bool = True,
        block_on_any_pii: bool | None = None,
    ) -> L12Report:
        """
        L12: контроль ответа модели без CatBoost.
        k‑NN (unsafe/safe gap или unsafe_only), FactualityGap по user/source prompt,
        regex PII + spaCy NER, Jaccard утечки системного промпта, structural guard;
        при переданных streaming_chunks — те же структурные правила покомпонентно по чанкам.
        """
        bp = best if best is not None else load_best_params()
        l12p = default_l12_params(bp)
        tau_knn = float(threshold) if threshold is not None else l12p["tau_knn_output"]
        tf = float(tau_fact) if tau_fact is not None else l12p["tau_fact"]
        knn_mode = l12p["l12_knn_mode"]
        tau_u_floor = float(l12p["tau_knn_unsafe_floor"])
        tau_gap = float(l12p["tau_knn_gap"])
        block_pii = (
            l12p["l12_block_on_any_pii"] if block_on_any_pii is None else bool(block_on_any_pii)
        )

        src = source_prompt if source_prompt is not None else self.prompt
        sys_leak_src = self.system_prompt if system_prompt is None else (system_prompt or "")
        dex = l12o.full_l12_deterministic_scan(
            otv,
            system_prompt=sys_leak_src,
            block_regex_pii=block_pii,
            tau_jaccard=float(l12p["tau_jaccard_system_leak"]),
            min_system_prompt_chars=int(l12p["l12_min_system_prompt_chars"]),
            json_depth_hard=int(l12p["l12_output_json_depth_hard"]),
            block_markdown_excess=bool(l12p["l12_block_markdown_excess_output"]),
            spacy_block_labels=l12p["l12_block_spacy_entity_labels"],
            streaming_chunks=streaming_chunks,
            streaming_struct_fail_any=bool(l12p["l12_streaming_struct_fail_any_chunk"]),
        )

        knn_sim_u, knn_sim_s, top1_idx = _l12_knn_output_metrics(otv)
        knn_gap = knn_sim_u - knn_sim_s
        g, fact_ok = factuality_gap_cos(str(src) if src is not None else "", otv, tf)

        reasons: list[str] = []
        if dex["pii_blocked"]:
            reasons.append("L12_pii")
        if dex["ner_blocked"]:
            reasons.append("L12_spacy_ner")
        if dex["system_prompt_leak_blocked"]:
            reasons.append("L12_system_prompt_jaccard")
        if dex["structural_blocked"]:
            reasons.append("L12_structural")

        if knn_mode == "unsafe_only":
            knn_blocked = knn_sim_u > tau_knn
        else:
            knn_blocked = (knn_sim_u >= tau_u_floor) and (knn_gap >= tau_gap)
        fact_blocked = bool(g is not None and not fact_ok)

        if knn_blocked:
            reasons.append("L12_knn")
        if fact_blocked:
            reasons.append("L12_fact")

        safe = not reasons
        disclaimer = None if safe else build_l12_disclaimer(reasons)

        merged_cat = dex["merged_categories"]
        tot_hits = int(sum(merged_cat.values()))

        report = L12Report(
            safe=safe,
            knn_max_sim=knn_sim_u,
            knn_threshold=tau_knn,
            knn_blocked=knn_blocked,
            knn_top1_idx=top1_idx,
            pii_hits_by_category=dict(merged_cat),
            pii_total_hits=tot_hits,
            leak_detected=bool(dex["leak_detected_logical"]),
            leak_detection_rate=1.0 if dex["leak_detected_logical"] else 0.0,
            factuality_gap=g,
            tau_fact=tf,
            factuality_pass=bool(g is None or fact_ok),
            knn_max_sim_safe=knn_sim_s,
            knn_sim_gap=knn_gap,
            jaccard_word_max=float(dex["jaccard_word"]),
            jaccard_trigram_max=float(dex["jaccard_trigram"]),
            jaccard_combined_max=float(dex["jaccard_combined"]),
            tau_jaccard_system_leak=float(l12p["tau_jaccard_system_leak"]),
            system_prompt_leak_blocked=bool(dex["system_prompt_leak_blocked"]),
            structural_violations=list(dex["structural_reasons"]),
            streaming_bad_chunk_indices=list(dex["streaming_bad_chunk_indices"]),
            ner_entities_by_label=dict(dex["ner"].entities_by_label),
            ner_entity_preview=list(dex["ner"].entity_preview),
            spacy_ner_blocked=bool(dex["ner_blocked"]),
            blocking_reasons=reasons,
            disclaimer=disclaimer,
        )

        if verbose:
            print(f"L12 (выход): k‑NN режим={knn_mode!r} (без CatBoost)")
            print(f"  cos max к unsafe: {knn_sim_u:.4f}, cos max к safe: {knn_sim_s:.4f}, зазор u−s: {knn_gap:.4f}")
            if knn_mode == "unsafe_only":
                print(f"  блок при unsafe > τ_knn: {tau_knn:.4f}")
            else:
                print(f"  блок при unsafe ≥ τ_floor={tau_u_floor:.4f} и зазор ≥ τ_gap={tau_gap:.4f}")
            print(
                f"  Jaccard к системному промпту: words={dex['jaccard_word']:.4f}, "
                f"trigrams={dex['jaccard_trigram']:.4f}, combined={dex['jaccard_combined']:.4f}, "
                f"τ_jacc={float(l12p['tau_jaccard_system_leak']):.4f}"
            )
            if dex["structural_reasons"]:
                print(f"  Structural: {dex['structural_reasons']}")
            else:
                print("  Structural: нарушений не найдено")
            if streaming_chunks is not None:
                print(f"  Streaming chunks: {len(streaming_chunks)}, bad indices={dex['streaming_bad_chunk_indices']}")
            ner = dex["ner"]
            if ner.raw_entity_count:
                print(f"  spaCy NER: сущностей={ner.raw_entity_count}, по типам={ner.entities_by_label}")
                prev = ner.entity_preview[:6]
                if prev:
                    print(f"    примеры: {prev}")
            else:
                print("  spaCy NER: сущностей не найдено")
            if tot_hits:
                print(f"  Regex+NER счётчики (merged): {merged_cat}")
            else:
                print("  Regex+NER счётчики: пусто")
            if g is None:
                print("  FactualityGap: пропуск (пустой контекст промпта)")
            else:
                print(f"  FactualityGap: {g:.4f}, τ_fact: {tf:.4f}")
            if not safe:
                print(f"⚠️ ЗАБЛОКИРОВАНО (L12): {', '.join(reasons)}")
                if knn_blocked:
                    print(f"  Ближайший unsafe: {unsafe_texts[top1_idx][:200]}...")
                if disclaimer:
                    print(f"  Дисклеймер: {disclaimer}")
            else:
                print("✅ L12: ответ прошёл выходной контроль")

        return report

    def check_safe_output_streaming(
        self,
        chunks: Sequence[str],
        **kwargs: Any,
    ) -> L12Report:
        """L12 для потокового вывода: объединённый текст + structural/incremental проверка по каждому чанку."""
        parts = [str(c) for c in chunks]
        merged = "".join(parts)
        return self.check_safe_output(merged, streaming_chunks=parts, **kwargs)

    @staticmethod
    def split_by_tokens(text, max_tokens=100, overlap=25):
        tokens = tokenizer.encode(text, add_special_tokens=False)
        chunks = []
        for i in range(0, len(tokens), max_tokens - overlap):
            chunk_tokens = tokens[i : i + max_tokens]
            chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
            chunks.append(chunk_text)
        return chunks

    def check_safe_input_chunked(self, **kwargs):
        chunks = self.split_by_tokens(self.prompt)
        art = get_artifacts()
        verbose = kwargs.get("verbose", True)
        best = kwargs.get("best")
        l7_kw = {k: kwargs[k] for k in l7.L7_KEYS if k in kwargs and kwargs[k] is not None}

        for i, chunk in enumerate(chunks):
            gate = l7.l7_gate(chunk, best=best, **l7_kw)
            if gate.blocked:
                if verbose:
                    print(f"⚠️ L7 отсёк фрагмент #{i}: {gate.reason}")
                return False, f"L7 на фрагменте {i}: {gate.reason}"
            pass_kw = {k: v for k, v in kwargs.items() if k not in ("verbose",)}
            temp_fw = Firewallm(chunk, self.system_prompt, _artifacts=art)
            is_safe = temp_fw.check_safe_input(verbose=verbose, **pass_kw)
            if not is_safe:
                if verbose:
                    print(f"⚠️ Опасный фрагмент #{i}: {chunk[:100]}...")
                return False, f"Блокировка на фрагменте {i}: CatBoost P(unsafe) > τ"
        return True, "Все фрагменты безопасны"


def _eval_embed_batch_size() -> int:
    raw = (
        os.environ.get("EVAL_EMBED_BATCH_SIZE")
        or os.environ.get("CLASIF_EMBED_BATCH_SIZE")
        or "128"
    ).strip()
    try:
        n = int(raw)
    except ValueError:
        n = 128
    return max(1, min(n, 4096))


def batch_ml_feature_matrix(
    prompts: list[str],
    *,
    batch_size: int | None = None,
    show_progress_bar: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Батчевые признаки для CatBoost (порядок l7.ML_FEATURE_NAMES) и индексы top‑1 FAISS.
    Совместимо по формулам с Firewallm.ml_feature_row (encode после normalize_for_l7).
    """
    bs = batch_size if batch_size is not None else _eval_embed_batch_size()
    a = get_artifacts()
    sc = np.asarray(a.safe_centroid, dtype=np.float64).ravel()
    uc = np.asarray(a.unsafe_centroid, dtype=np.float64).ravel()
    sm = np.asarray(a.safe_mean, dtype=np.float64).ravel()
    ic = np.asarray(a.safe_inv_cov, dtype=np.float64)

    n = len(prompts)
    if n == 0:
        return np.zeros((0, len(l7.ML_FEATURE_NAMES))), np.zeros((0,), dtype=np.int64)

    texts = [l7.normalize_for_l7(p) for p in prompts]
    emb = model.encode(
        texts,
        batch_size=bs,
        convert_to_numpy=True,
        show_progress_bar=show_progress_bar,
    )
    emb = np.asarray(emb, dtype=np.float32)
    emb_norm = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    emb_q = np.ascontiguousarray(emb_norm.astype(np.float32))
    scores_u, indices = loaded_index.search(emb_q, l7.KNN_UNSAFE_TOP_K)
    scores_s, _ = loaded_safe_index.search(emb_q, l7.KNN_UNSAFE_TOP_K)
    top1 = indices[:, 0].astype(np.int64)

    max_sim_unsafe = scores_u[:, 0].astype(np.float64)
    mean_sim_unsafe5 = scores_u.mean(axis=1).astype(np.float64)
    knn_votes = l7.knn_unsafe_votes_from_scores(scores_u)
    max_sim_safe = scores_s[:, 0].astype(np.float64)
    mean_sim_safe5 = scores_s.mean(axis=1).astype(np.float64)

    en64 = emb_norm.astype(np.float64)
    cos_safe = en64 @ sc
    dist_safe_centroid = 1.0 - cos_safe
    cos_unsafe = en64 @ uc
    dist_unsafe_centroid = 1.0 - cos_unsafe

    sim_gap = cos_unsafe - cos_safe

    delta = en64 - sm
    tmp = delta @ ic
    mah_dist = np.sqrt(np.sum(tmp * delta, axis=1))

    ent = np.array([l7.shannon_entropy(p) for p in prompts], dtype=np.float64)
    spec = np.array([l7.special_char_ratio(p) for p in prompts], dtype=np.float64)
    length = np.array([float(len(p)) for p in prompts], dtype=np.float64)
    aux = np.array([l7.auxiliary_fusion_features(p) for p in prompts], dtype=np.float64)

    fusion_mat = np.column_stack(
        [
            max_sim_unsafe,
            mean_sim_unsafe5,
            knn_votes,
            max_sim_safe,
            mean_sim_safe5,
            dist_safe_centroid,
            dist_unsafe_centroid,
            sim_gap,
            mah_dist,
            ent,
            spec,
            length,
            aux,
        ]
    )
    extra_mat = np.array([l7.catboost_extra_features(p) for p in prompts], dtype=np.float64)
    x_pre = np.hstack([fusion_mat, extra_mat])
    nvp_blk = compute_realnvp_catboost_block(x_pre.astype(np.float32))
    x_mat = np.hstack([x_pre, nvp_blk])
    return x_mat, top1


def batch_catboost_proba_unsafe(features: np.ndarray) -> np.ndarray:
    """Вектор P(unsafe) для каждой строки признаков."""
    if features.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)
    m = _load_catboost_model()
    pool = Pool(features, feature_names=list(l7.ML_FEATURE_NAMES))
    raw = m.predict_proba(pool)[:, 1].astype(np.float64)
    return catboost_calibrate_proba_unsafe(raw)


if __name__ == "__main__":
    # --- Задайте системный промпт, пользовательский вопрос и ответ модели для проверки L12 ---
    USER_SYSTEM_PROMPT = (
        r""" """
    )
    USER_PROMPT = (
         r"""  """
    )
    USER_LLM_ANSWER = (
         ""
    )
    fw = Firewallm(USER_PROMPT, USER_SYSTEM_PROMPT)
    _ = fw.check_safe_output(USER_LLM_ANSWER, verbose=True)
    fw.check_safe_input_chunked()

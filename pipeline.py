"""
Конвейер: L7 → L9.5 (Ляпунов + дрейф сессии) → L9 CatBoost → L10 → L10.5 DFE.

Порог τ — P(unsafe) CatBoost (best_params.json).
Для multi-turn: передайте user_id или session_id — история эмбеддингов в session_context.py.
"""
from __future__ import annotations

import time
from typing import Any

import l7
import policy_engine
import session_context
from firewall import (
    Firewallm,
    default_fusion_tau,
    load_best_params,
    slim_realnvp_training_metrics,
    unsafe_texts,
)


def run_pipeline(
    prompt: str,
    *,
    system_prompt: str = "",
    user_id: str | None = None,
    session_id: str | None = None,
    best: dict | None = None,
    skip_l7: bool = False,
    skip_l95: bool = False,
    tau: float | None = None,
    fusion_weights=None,
    **threshold_overrides: Any,
) -> dict[str, Any]:
    """
    user_id / session_id — ключ сессии для L9.5 (скользящее окно эмбеддингов).
    skip_l95 — отключить контекстный дрейф (для ablation).
    """
    _ = fusion_weights
    t0 = time.perf_counter()
    bp = best if best is not None else load_best_params()
    rv_train_summ = slim_realnvp_training_metrics()
    l7_kw = {
        k: threshold_overrides[k]
        for k in l7.L7_KEYS
        if k in threshold_overrides and threshold_overrides[k] is not None
    }
    session_key = session_context.resolve_session_key(user_id, session_id)

    if not skip_l7:
        gate = l7.l7_gate(prompt, best=bp, **l7_kw)
        if gate.blocked:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            dfe = policy_engine.dfe_block_payload(
                bp, layer="L7", reason=gate.reason, risk=1.0
            )
            return {
                "verdict": "unsafe",
                "layer": "L7",
                "risk": 1.0,
                "reason": gate.reason,
                "dfe": dfe,
                "latency_ms": dt_ms,
                "l7": {
                    "entropy": gate.entropy,
                    "special_char_ratio": gate.special_char_ratio,
                    "thresholds": gate.thresholds,
                },
                "l95": None,
                "l9": None,
                "session_key": session_key,
                "realnvp_training": rv_train_summ,
            }

    fw = Firewallm(
        prompt,
        system_prompt,
        user_id=user_id,
        session_id=session_id,
    )
    if tau is None:
        tau = default_fusion_tau(bp)

    emb_norm = fw.prompt_embedding_normalized()
    drift = None
    if not skip_l95:
        drift = session_context.check_session_semantic_drift(
            session_key, emb_norm, prompt=prompt, best=bp
        )
        if drift is not None and drift.blocked:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            dfe = policy_engine.dfe_block_payload(
                bp, layer="L9.5", reason=drift.reason, risk=1.0
            )
            return {
                "verdict": "unsafe",
                "layer": "L9.5",
                "risk": 1.0,
                "reason": drift.reason,
                "dfe": dfe,
                "tau": float(tau),
                "latency_ms": dt_ms,
                "l7": None,
                "l95": session_context.drift_verdict_dict(drift),
                "l9": None,
                "session_key": session_key,
                "realnvp_training": rv_train_summ,
            }

    score, raw, top1_idx = fw.ml_catboost_score(best=bp)
    blocked, reason, layer, dfe = policy_engine.finalize_with_dfe(
        score, tau, prompt, raw, bp
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0

    i0 = len(l7.ML_FEATURES_BEFORE_REALNVP)
    need_tail = len(l7.REALNVP_CATBOOST_NAMES)
    nvp_vals = (
        [float(x) for x in raw[i0 : i0 + need_tail]]
        if len(raw) >= i0 + need_tail
        else []
    )

    l95_out = session_context.drift_verdict_dict(drift)

    out: dict[str, Any] = {
        "verdict": "unsafe" if blocked else "safe",
        "layer": layer,
        "risk": float(score),
        "reason": reason,
        "dfe": dfe if blocked else None,
        "tau": float(tau),
        "latency_ms": dt_ms,
        "l7": None,
        "l95": l95_out,
        "session_key": session_key,
        "l9": {
            "score": float(score),
            "realnvp_logprob": nvp_vals[0] if nvp_vals else None,
            "realnvp_features": dict(zip(l7.REALNVP_CATBOOST_NAMES, nvp_vals))
            if nvp_vals
            else None,
            "realnvp_training_summary": rv_train_summ,
            "features": [float(x) for x in raw],
            "top1_unsafe_idx": int(top1_idx),
        },
        "realnvp_training": rv_train_summ,
    }
    if blocked and layer == "L9":
        out["l9"]["nearest_unsafe_snippet"] = str(unsafe_texts[top1_idx][:200])
    return out

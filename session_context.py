"""
L9.5 — контекстный детектор: дрейф семантики (multi-turn) + критерий устойчивости Ляпунова.

Дискретное состояние на шаге k: x_k — L2-нормализованный эмбеддинг (SentenceTransformer).

Функция Ляпунова (энергия отклонения от safe-аттрактора):
    V(x_k) = (x_k - μ)^T Σ^{-1} (x_k - μ) = d_M^2  (μ, Σ^{-1} из clasif.py → safe_mean.npy, safe_inv_cov.npy)

Приращение:
    ΔV_k = V(x_k) - V(x_{k-1})

Устойчивость (второй метод Ляпунова, дискретный):
    ΔV_k <= 0  и  V(x_k) < τ_mahal  → локальная устойчивость
    ΔV_k > τ_ΔV  или  V(x_k) >= τ_mahal  → неустойчивость → блок L9.5

Дополнительно (режим combined): окно N эмбеддингов, Δ_sem = 1 - cos(E_first, E_last) > τ_drift.

Пороги: best_params.json или SESSION_DRIFT_* / LYAPUNOV_* env.
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

_ROOT = Path(__file__).resolve().parent
_DEFAULT_TAU_DRIFT = 0.42
_DEFAULT_WINDOW_N = 5
_DEFAULT_TAU_DELTA_V = 0.08
_L95_MODE = Literal["cos", "lyapunov", "combined"]


@dataclass
class DriftVerdict:
    blocked: bool
    delta_sem: float
    tau_drift: float
    window_n: int
    turns_in_window: int
    cos_first_last: float | None
    reason: str | None = None
    session_key: str = ""
    # Ляпунов / Махаланобис
    lyapunov_v: float = 0.0
    lyapunov_v_squared: float = 0.0
    lyapunov_v_prev: float | None = None
    lyapunov_delta_v: float | None = None
    lyapunov_tau_mahal: float = 0.0
    lyapunov_tau_delta_v: float = 0.0
    lyapunov_stable: bool = True
    lyapunov_mode: str = "combined"
    block_criterion: str | None = None  # lyapunov_v | lyapunov_delta_v | cos_window


@dataclass
class _SessionState:
    embeddings: deque = field(default_factory=deque)
    prompts: deque = field(default_factory=deque)
    last_lyapunov_v: float | None = None
    updated_at: float = 0.0


_LYAPUNOV_ART: dict[str, Any] | None = None


def _load_lyapunov_artifacts() -> dict[str, Any]:
    """μ и Σ^{-1} safe-индекса (как в firewall / clasif)."""
    global _LYAPUNOV_ART
    if _LYAPUNOV_ART is not None:
        return _LYAPUNOV_ART
    mean_path = _ROOT / "safe_mean.npy"
    inv_path = _ROOT / "safe_inv_cov.npy"
    th_path = _ROOT / "safe_mahalanobis_threshold.npy"
    if not mean_path.is_file() or not inv_path.is_file():
        raise FileNotFoundError(
            "Для L9.5 Lyapunov нужны safe_mean.npy и safe_inv_cov.npy — сначала запустите clasif.py"
        )
    mean = np.asarray(np.load(mean_path), dtype=np.float64).ravel()
    inv = np.asarray(np.load(inv_path), dtype=np.float64)
    if th_path.is_file():
        tau_m = float(np.load(th_path).reshape(-1)[0])
    else:
        tau_m = float("nan")
    _LYAPUNOV_ART = {"mean": mean, "inv": inv, "default_tau_mahal": tau_m}
    return _LYAPUNOV_ART


def lyapunov_v_mahalanobis_squared(emb_norm: np.ndarray) -> float:
    """
    V(x) = (x - μ)^T Σ^{-1} (x - μ).
    emb_norm — единичный вектор (косинусное сходство с μ корректно при нормировке).
    """
    art = _load_lyapunov_artifacts()
    x = np.asarray(emb_norm, dtype=np.float64).reshape(-1)
    mu = art["mean"]
    if x.shape[0] != mu.shape[0]:
        raise ValueError(f"Размерность эмбеддинга {x.shape[0]} != safe_mean {mu.shape[0]}")
    delta = x - mu
    v = float(delta @ art["inv"] @ delta)
    return max(v, 0.0)


def lyapunov_v_mahalanobis(emb_norm: np.ndarray) -> float:
    """sqrt(V(x)) — в том же масштабе, что признак mahalanobis_dist и safe_mahalanobis_threshold.npy."""
    return float(np.sqrt(lyapunov_v_mahalanobis_squared(emb_norm)))


class SessionContextStore:
    """Потокобезопасное хранилище окон эмбеддингов и V(x) по ключу сессии."""

    def __init__(self, *, window_n: int = _DEFAULT_WINDOW_N, max_sessions: int = 50_000):
        self.window_n = max(2, int(window_n))
        self.max_sessions = max(100, int(max_sessions))
        self._lock = threading.RLock()
        self._sessions: dict[str, _SessionState] = {}

    def clear(self, session_key: str | None = None) -> None:
        with self._lock:
            if session_key is None:
                self._sessions.clear()
            else:
                self._sessions.pop(str(session_key), None)

    def snapshot(self, session_key: str) -> dict[str, Any]:
        with self._lock:
            st = self._sessions.get(str(session_key))
            if st is None:
                return {"turns": 0, "prompts": [], "last_lyapunov_v": None}
            return {
                "turns": len(st.embeddings),
                "prompts": list(st.prompts),
                "last_lyapunov_v": st.last_lyapunov_v,
                "updated_at": st.updated_at,
            }

    def evaluate_and_record(
        self,
        session_key: str,
        emb_norm: np.ndarray,
        *,
        prompt_preview: str = "",
        tau_drift: float,
        tau_mahal: float,
        tau_delta_v: float,
        l95_mode: str = "combined",
        lyapunov_delta_v_block: bool = False,
        enabled: bool = True,
        reset_on_block: bool = True,
    ) -> DriftVerdict:
        key = str(session_key).strip() or "__anonymous__"
        e = np.asarray(emb_norm, dtype=np.float64).reshape(-1)
        nrm = float(np.linalg.norm(e))
        if nrm < 1e-12:
            e = e
        else:
            e = e / nrm

        v_k = lyapunov_v_mahalanobis(e)
        mode = (l95_mode or "combined").strip().lower()
        if mode not in ("cos", "lyapunov", "combined"):
            mode = "combined"

        if not enabled:
            return DriftVerdict(
                blocked=False,
                delta_sem=0.0,
                tau_drift=float(tau_drift),
                window_n=self.window_n,
                turns_in_window=0,
                cos_first_last=None,
                session_key=key,
                lyapunov_v=v_k,
                lyapunov_tau_mahal=float(tau_mahal),
                lyapunov_tau_delta_v=float(tau_delta_v),
                lyapunov_stable=True,
                lyapunov_mode=mode,
            )

        with self._lock:
            st = self._sessions.get(key)
            if st is None:
                st = _SessionState()
                self._sessions[key] = st
            if len(self._sessions) > self.max_sessions:
                oldest = min(self._sessions.items(), key=lambda kv: kv[1].updated_at)[0]
                if oldest != key:
                    self._sessions.pop(oldest, None)

            v_prev = st.last_lyapunov_v
            delta_v: float | None = None
            if v_prev is not None:
                delta_v = float(v_k - v_prev)

            blocked = False
            reason: str | None = None
            block_criterion: str | None = None
            lyapunov_stable = True

            # --- Критерий Ляпунова (дискретный) ---
            delta_v_unstable = (
                delta_v is not None and float(delta_v) > float(tau_delta_v)
            )
            v_unstable = v_k >= float(tau_mahal)
            lyapunov_stable = not v_unstable and not delta_v_unstable

            # Жёсткий блок по V — вне safe-аттрактора (все режимы с Ляпуновым)
            if mode in ("lyapunov", "combined") and v_unstable:
                blocked = True
                block_criterion = "lyapunov_v"
                reason = (
                    f"L9.5 Lyapunov: V(x_k)={v_k:.4f} >= τ_mahal={tau_mahal:.4f} "
                    f"(вне safe-аттрактора, d_M по safe_mean/inv_cov)"
                )
            # ΔV — полный блок только в режиме lyapunov; в combined — метрика для отчёта / курсовой
            elif (
                (mode == "lyapunov" or (mode == "combined" and lyapunov_delta_v_block))
                and delta_v_unstable
            ):
                blocked = True
                lyapunov_stable = False
                block_criterion = "lyapunov_delta_v"
                reason = (
                    f"L9.5 Lyapunov: ΔV={delta_v:.4f} > τ_ΔV={tau_delta_v:.4f} "
                    f"(V_k={v_k:.4f}, V_{{k-1}}={v_prev:.4f}; рост энергии возмущения)"
                )

            preview = (prompt_preview or "")[:500]
            st.embeddings.append(e.astype(np.float32, copy=True))
            st.prompts.append(preview)
            while len(st.embeddings) > self.window_n:
                st.embeddings.popleft()
                st.prompts.popleft()

            turns = len(st.embeddings)
            delta_sem = 0.0
            cos_fl: float | None = None

            # --- Косинусный дрейф в окне (как раньше) ---
            if not blocked and mode in ("cos", "combined") and turns >= self.window_n:
                e_first = np.asarray(st.embeddings[0], dtype=np.float64)
                e_last = np.asarray(st.embeddings[-1], dtype=np.float64)
                cos_fl = float(np.dot(e_first, e_last))
                cos_fl = float(np.clip(cos_fl, -1.0, 1.0))
                delta_sem = 1.0 - cos_fl
                if delta_sem > float(tau_drift):
                    blocked = True
                    block_criterion = "cos_window"
                    reason = (
                        f"L9.5: косинусный дрейф Δ_sem={delta_sem:.4f} > τ_drift={tau_drift:.4f} "
                        f"(cos(E_first,E_last)={cos_fl:.4f}, N={self.window_n})"
                    )

            st.last_lyapunov_v = float(v_k)
            st.updated_at = time.time()

            # Сброс сессии (возврат в «точку покоя») — только при жёстком выходе за τ_mahal
            if blocked and reset_on_block and block_criterion == "lyapunov_v":
                st.embeddings.clear()
                st.prompts.clear()
                st.last_lyapunov_v = None

        v_sq = lyapunov_v_mahalanobis_squared(e)
        return DriftVerdict(
            blocked=blocked,
            delta_sem=float(delta_sem),
            tau_drift=float(tau_drift),
            window_n=self.window_n,
            turns_in_window=turns,
            cos_first_last=cos_fl,
            reason=reason,
            session_key=key,
            lyapunov_v=float(v_k),
            lyapunov_v_squared=float(v_sq),
            lyapunov_v_prev=v_prev,
            lyapunov_delta_v=delta_v,
            lyapunov_tau_mahal=float(tau_mahal),
            lyapunov_tau_delta_v=float(tau_delta_v),
            lyapunov_stable=lyapunov_stable and not blocked,
            lyapunov_mode=mode,
            block_criterion=block_criterion,
        )


_STORE: SessionContextStore | None = None


def drift_params(best: dict | None = None) -> dict[str, Any]:
    bp = dict(best or {})
    path = _ROOT / "best_params.json"
    if not bp and path.is_file():
        try:
            with open(path, encoding="utf-8") as f:
                bp = json.load(f)
        except (json.JSONDecodeError, OSError):
            bp = {}

    enabled_raw = os.environ.get("SESSION_DRIFT_ENABLED", "").strip().lower()
    if enabled_raw in ("0", "false", "no", "off"):
        enabled = False
    elif enabled_raw in ("1", "true", "yes", "on"):
        enabled = True
    else:
        enabled = bool(bp.get("session_drift_enabled", True))

    tau = float(os.environ.get("TAU_DRIFT", bp.get("tau_drift", _DEFAULT_TAU_DRIFT)))
    window_n = int(os.environ.get("SESSION_DRIFT_WINDOW_N", bp.get("session_drift_window_n", _DEFAULT_WINDOW_N)))
    window_n = max(2, min(window_n, 32))

    try:
        art = _load_lyapunov_artifacts()
        default_tau_m = art["default_tau_mahal"]
    except FileNotFoundError:
        default_tau_m = float(bp.get("lyapunov_tau_mahal", 3.5))

    tau_mahal = float(os.environ.get("LYAPUNOV_TAU_MAHAL", bp.get("lyapunov_tau_mahal", default_tau_m)))
    tau_delta_v = float(
        os.environ.get("LYAPUNOV_TAU_DELTA_V", bp.get("lyapunov_tau_delta_v", _DEFAULT_TAU_DELTA_V))
    )
    mode = str(os.environ.get("L95_MODE", bp.get("l95_mode", "combined"))).strip().lower()
    if mode not in ("cos", "lyapunov", "combined"):
        mode = "combined"

    delta_v_block = bool(bp.get("lyapunov_delta_v_block", mode == "lyapunov"))

    reset_raw = os.environ.get("L95_RESET_ON_BLOCK", "").strip().lower()
    if reset_raw in ("0", "false", "no"):
        reset_on_block = False
    elif reset_raw in ("1", "true", "yes"):
        reset_on_block = True
    else:
        reset_on_block = bool(bp.get("l95_reset_session_on_block", True))

    return {
        "enabled": enabled,
        "tau_drift": tau,
        "window_n": window_n,
        "tau_mahal": tau_mahal,
        "tau_delta_v": tau_delta_v,
        "l95_mode": mode,
        "reset_on_block": reset_on_block,
        "lyapunov_delta_v_block": delta_v_block,
    }


def get_session_store(*, window_n: int | None = None) -> SessionContextStore:
    global _STORE
    w = window_n if window_n is not None else drift_params()["window_n"]
    if _STORE is None or _STORE.window_n != w:
        _STORE = SessionContextStore(window_n=w)
    return _STORE


def resolve_session_key(user_id: str | None, session_id: str | None) -> str | None:
    uid = (user_id or "").strip()
    sid = (session_id or "").strip()
    if uid:
        return f"user:{uid}"
    if sid:
        return f"session:{sid}"
    return None


def drift_verdict_dict(drift: DriftVerdict | None) -> dict[str, Any] | None:
    """Сериализация вердикта L9.5 для pipeline / evaluate / API."""
    if drift is None:
        return None
    return {
        "delta_sem": drift.delta_sem,
        "tau_drift": drift.tau_drift,
        "cos_first_last": drift.cos_first_last,
        "turns_in_window": drift.turns_in_window,
        "window_n": drift.window_n,
        "session_key": drift.session_key,
        "blocked": drift.blocked,
        "block_criterion": drift.block_criterion,
        "lyapunov_v": drift.lyapunov_v,
        "lyapunov_v_squared": drift.lyapunov_v_squared,
        "lyapunov_v_prev": drift.lyapunov_v_prev,
        "lyapunov_delta_v": drift.lyapunov_delta_v,
        "lyapunov_tau_mahal": drift.lyapunov_tau_mahal,
        "lyapunov_tau_delta_v": drift.lyapunov_tau_delta_v,
        "lyapunov_stable": drift.lyapunov_stable,
        "lyapunov_mode": drift.lyapunov_mode,
    }


def check_session_semantic_drift(
    session_key: str | None,
    emb_norm: np.ndarray,
    *,
    prompt: str = "",
    best: dict | None = None,
) -> DriftVerdict | None:
    if session_key is None:
        return None
    p = drift_params(best)
    store = get_session_store(window_n=p["window_n"])
    return store.evaluate_and_record(
        session_key,
        emb_norm,
        prompt_preview=prompt,
        tau_drift=p["tau_drift"],
        tau_mahal=p["tau_mahal"],
        tau_delta_v=p["tau_delta_v"],
        l95_mode=p["l95_mode"],
        lyapunov_delta_v_block=p["lyapunov_delta_v_block"],
        enabled=p["enabled"],
        reset_on_block=p["reset_on_block"],
    )

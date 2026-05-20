"""
Инференс RealNVP только по «пре-признакам» (до блока REALNVP_CATBOOST_NAMES).
Производные признаки для CatBoost считаются здесь; без импорта тяжёлого firewall.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

import l7
from realnvp_flow import build_realnvp, log_prob_numpy

_ROOT = Path(__file__).resolve().parent
_PACK_PATH = _ROOT / "realnvp_pack.pt"

_bundle: Any = None  # dict | False
_warned_missing = False
_warned_dim = False


def _default_lp_meta() -> dict[str, Any]:
    return {
        "clip_lo": -20.0,
        "clip_hi": 30.0,
        "train_mean": 0.0,
        "train_std": 1.0,
        "ref_p05": 0.0,
        "ref_p01": 0.0,
        "ref_sorted": np.array([-1e9, 1e9], dtype=np.float64),
    }


def _load_bundle() -> dict | None:
    global _bundle
    if _bundle is False:
        return None
    if _bundle is not None:
        return _bundle
    if not _PACK_PATH.is_file():
        _bundle = False
        return None
    try:
        blob = torch.load(_PACK_PATH, map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(_PACK_PATH, map_location="cpu")
    dim_expect = len(l7.ML_FEATURES_BEFORE_REALNVP)
    dim = int(blob["feature_dim"])
    if dim != dim_expect:
        global _warned_dim
        if not _warned_dim:
            print(
                f"realnvp_pack.pt: feature_dim={dim} != len(ML_FEATURES_BEFORE_REALNVP)={dim_expect} — "
                "блок RealNVP-признаков заполнится нулями (переобучите train_realnvp.py)."
            )
            _warned_dim = True
        _bundle = False
        return None
    nc = int(blob.get("n_couplings", 10))
    hd = int(blob.get("hidden_dim", 160))
    model = build_realnvp(dim, n_couplings=nc, hidden_dim=hd)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    mean = torch.from_numpy(np.asarray(blob["mean"], dtype=np.float32))
    std = torch.from_numpy(np.asarray(blob["std"], dtype=np.float32))
    meta_raw = blob.get("logprob_catboost_meta")
    if isinstance(meta_raw, dict):
        rs = meta_raw.get("ref_sorted")
        if rs is not None:
            rs_arr = np.asarray(rs, dtype=np.float64).reshape(-1)
            if rs_arr.size == 0:
                rs_arr = _default_lp_meta()["ref_sorted"]
        else:
            rs_arr = _default_lp_meta()["ref_sorted"]
        meta = {
            "clip_lo": float(meta_raw.get("clip_lo", -20.0)),
            "clip_hi": float(meta_raw.get("clip_hi", 30.0)),
            "train_mean": float(meta_raw.get("train_mean", 0.0)),
            "train_std": max(float(meta_raw.get("train_std", 1.0)), 1e-6),
            "ref_p05": float(meta_raw.get("ref_p05", 0.0)),
            "ref_p01": float(meta_raw.get("ref_p01", 0.0)),
            "ref_sorted": rs_arr,
        }
    else:
        meta = _default_lp_meta()
    _bundle = {"model": model, "mean": mean, "std": std, "lp_meta": meta}
    return _bundle


def logprob_pre_features(X_pre: np.ndarray) -> np.ndarray:
    """
    Сырой log p(x_pre) для каждой строки (диагностика / обучение метаданных).
    Нет пака / SKIP_REALNVP / ошибка размерности → 0.0.
    """
    global _warned_missing
    x = np.asarray(X_pre, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != len(l7.ML_FEATURES_BEFORE_REALNVP):
        raise ValueError(
            f"RealNVP ожидает (N, {len(l7.ML_FEATURES_BEFORE_REALNVP)}), получено {x.shape}"
        )
    n = x.shape[0]
    if os.environ.get("SKIP_REALNVP", "").strip().lower() in ("1", "true", "yes", "on"):
        return np.zeros((n,), dtype=np.float64)
    b = _load_bundle()
    if b is None:
        if not _warned_missing:
            print(
                "Нет realnvp_pack.pt — блок RealNVP-признаков будет нулевым. "
                "Обучение: python train_realnvp.py"
            )
            _warned_missing = True
        return np.zeros((n,), dtype=np.float64)
    lp = log_prob_numpy(b["model"], b["mean"], b["std"], x, device="cpu")
    out = np.asarray(lp, dtype=np.float64).reshape(-1)
    out[~np.isfinite(out)] = 0.0
    return out


def catboost_realnvp_columns(X_pre: np.ndarray, *, lp_raw: np.ndarray | None = None) -> np.ndarray:
    """
    Матрица (N, len(REALNVP_CATBOOST_NAMES)) для CatBoost.
    Если передан lp_raw — берётся он (ускорение при уже посчитанном log p).
    """
    x = np.asarray(X_pre, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != len(l7.ML_FEATURES_BEFORE_REALNVP):
        raise ValueError(
            f"RealNVP ожидает (N, {len(l7.ML_FEATURES_BEFORE_REALNVP)}), получено {x.shape}"
        )
    n = x.shape[0]
    k = len(l7.REALNVP_CATBOOST_NAMES)
    zblk = np.zeros((n, k), dtype=np.float64)

    if os.environ.get("SKIP_REALNVP", "").strip().lower() in ("1", "true", "yes", "on"):
        return zblk

    b = _load_bundle()
    if b is None:
        global _warned_missing
        if not _warned_missing:
            print(
                "Нет realnvp_pack.pt — блок RealNVP-признаков будет нулевым. "
                "Обучение: python train_realnvp.py"
            )
            _warned_missing = True
        return zblk

    meta = b.get("lp_meta") or _default_lp_meta()
    clip_lo = float(meta["clip_lo"])
    clip_hi = float(meta["clip_hi"])
    mu = float(meta["train_mean"])
    sig = float(meta["train_std"])
    p05 = float(meta["ref_p05"])
    ref = np.asarray(meta["ref_sorted"], dtype=np.float64).reshape(-1)

    if lp_raw is None:
        lp = logprob_pre_features(x)
    else:
        lp = np.asarray(lp_raw, dtype=np.float64).reshape(-1)
        if lp.shape[0] != n:
            raise ValueError(f"lp_raw размера {lp.shape[0]}, ожид. {n}")

    fin = np.isfinite(lp)
    lp_use = np.where(fin, lp, 0.0)

    clip = np.clip(lp_use, clip_lo, clip_hi)
    z = (lp_use - mu) / sig
    tail = np.maximum(0.0, p05 - lp_use)
    ood = (lp_use < p05).astype(np.float64)

    if ref.size >= 2:
        pct = np.searchsorted(ref, lp_use, side="right").astype(np.float64) / float(ref.size)
    else:
        pct = np.full(n, 0.5, dtype=np.float64)

    zblk[:, 0] = clip
    zblk[:, 1] = z
    zblk[:, 2] = tail
    zblk[:, 3] = ood
    zblk[:, 4] = pct
    return zblk


def pack_exists() -> bool:
    return _PACK_PATH.is_file()

"""
Обучение RealNVP только на safe-строках из catboost_train_features.csv (после clasif.py).

Сохраняет:
  • realnvp_pack.pt — веса, mean/std, порог;
  • realnvp_training_metrics.json — метрики по эпохам (log p, NLL, bpd) и сводка для firewall/pipeline.

Запуск из каталога firewallm:

  python train_realnvp.py
  python train_realnvp.py --epochs 80 --device cuda

Опционально удалить устаревшие ключи realnvp_* из best_params.json:

  python train_realnvp.py --patch-best-params
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import l7
from realnvp_flow import RealNVPFirewall, build_realnvp, standardize_rows

_ROOT = Path(__file__).resolve().parent
_DEFAULT_CSV = _ROOT / "catboost_train_features.csv"
_PACK_PATH = _ROOT / "realnvp_pack.pt"
_METRICS_PATH = _ROOT / "realnvp_training_metrics.json"
_BEST_JSON = _ROOT / "best_params.json"


def _device_arg(s: str) -> torch.device:
    s = (s or "cpu").strip().lower()
    if s == "cuda":
        if not torch.cuda.is_available():
            print("CUDA недоступна, используется cpu.")
            return torch.device("cpu")
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def _log_prob_batch_stats(
    model: RealNVPFirewall,
    X: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    batch_size: int,
    split_name: str,
) -> dict[str, Any]:
    """Полный проход по тензору X на GPU/CPU; возвращает агрегаты по log p(x)."""
    model.eval()
    dim_f = float(model.dim)
    chunks: list[np.ndarray] = []
    n = X.shape[0]
    for start in range(0, n, batch_size):
        xb = X[start : start + batch_size]
        xn = standardize_rows(xb, mean, std)
        lp = model.log_prob(xn).detach().float().cpu().numpy()
        chunks.append(lp)
    lp_all = np.concatenate(chunks, axis=0) if chunks else np.zeros((0,), dtype=np.float64)
    finite = np.isfinite(lp_all)
    finite_frac = float(np.mean(finite)) if lp_all.size else 0.0
    lp_f = lp_all[finite]
    if lp_f.size == 0:
        return {
            "split": split_name,
            "n": int(n),
            "finite_frac": finite_frac,
            "log_prob_mean": float("nan"),
            "log_prob_std": float("nan"),
            "log_prob_min": float("nan"),
            "log_prob_max": float("nan"),
            "nll_mean": float("nan"),
            "bpd": float("nan"),
        }
    m = float(np.mean(lp_f))
    bpd = float(-m / (dim_f * math.log(2.0)))
    return {
        "split": split_name,
        "n": int(n),
        "finite_frac": finite_frac,
        "log_prob_mean": m,
        "log_prob_std": float(np.std(lp_f)),
        "log_prob_min": float(np.min(lp_f)),
        "log_prob_max": float(np.max(lp_f)),
        "nll_mean": float(-m),
        "bpd": bpd,
    }


@torch.no_grad()
def _collect_log_probs_rowwise(
    model: RealNVPFirewall,
    X_np: np.ndarray,
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Вектор log p(x) для каждой строки X_np (конечные значения; неfinite → nan)."""
    model.eval()
    n = X_np.shape[0]
    out = np.full((n,), np.nan, dtype=np.float64)
    if n == 0:
        return out
    X_t_all = torch.from_numpy(X_np.astype(np.float32)).to(device)
    for start in range(0, n, batch_size):
        sl = slice(start, start + batch_size)
        xb = X_t_all[sl]
        xn = standardize_rows(xb, mean, std)
        lp = model.log_prob(xn).detach().float().cpu().numpy().reshape(-1)
        out[start : start + len(lp)] = lp.astype(np.float64, copy=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Обучить RealNVP на safe-признаках (catboost_train_features.csv).")
    ap.add_argument("--csv", type=Path, default=_DEFAULT_CSV, help="CSV после clasif.py")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--infer-batch-size", type=int, default=2048, help="Батч для расчёта метрик log p")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--n-couplings", type=int, default=18)
    ap.add_argument("--hidden", type=int, default=160)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument(
        "--patch-best-params",
        action="store_true",
        help="Удалить устаревшие realnvp_enabled / realnvp_log_prob_min из best_params.json",
    )
    args = ap.parse_args()

    infer_bs = max(32, int(args.infer_batch_size))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = _device_arg(args.device)

    if not args.csv.is_file():
        raise SystemExit(f"Нет файла {args.csv}. Сначала выполните clasif.py.")

    df = pd.read_csv(args.csv)
    need = list(l7.ML_FEATURES_BEFORE_REALNVP)
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise SystemExit(f"В CSV нет пре-признаков ML_FEATURES_BEFORE_REALNVP: {missing[:8]}…")
    if "label" not in df.columns:
        raise SystemExit("В CSV нет колонки label (0=safe, 1=unsafe).")

    X_all = df[need].to_numpy(dtype=np.float64)
    y = df["label"].to_numpy()
    X_safe = X_all[y == 0]
    if len(X_safe) < 500:
        raise SystemExit(f"Слишком мало safe-примеров: {len(X_safe)} (нужно несколько сотен+).")

    n = len(X_safe)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n)
    X_safe = X_safe[perm]
    n_val = max(1, int(n * args.val_frac))
    X_tr = X_safe[:-n_val]
    X_val = X_safe[-n_val:]

    mean_np = X_tr.mean(axis=0)
    std_np = X_tr.std(axis=0)
    std_np = np.where(std_np < 1e-6, 1e-6, std_np)

    mean = torch.from_numpy(mean_np.astype(np.float32)).to(dev)
    std = torch.from_numpy(std_np.astype(np.float32)).to(dev)

    dim = len(need)
    model = build_realnvp(dim, n_couplings=args.n_couplings, hidden_dim=args.hidden).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    X_tr_t = torch.from_numpy(X_tr.astype(np.float32)).to(dev)
    X_val_t = torch.from_numpy(X_val.astype(np.float32)).to(dev)

    n_tr = X_tr_t.shape[0]
    epoch_rows: list[dict[str, Any]] = []

    print(
        "Метрики: log_prob_mean — среднее log p(x) под моделью; "
        "nll_mean = −log_prob_mean; bpd = nll_mean / (D·ln2) — биты на признак.\n"
        f"D={dim}, train_safe={n_tr}, val_safe={len(X_val)}\n"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm_t = torch.randperm(n_tr, device=dev)
        batch_losses: list[float] = []
        for start in range(0, n_tr, args.batch_size):
            idx = perm_t[start : start + args.batch_size]
            xb = X_tr_t[idx]
            xn = standardize_rows(xb, mean, std)
            lp = model.log_prob(xn)
            loss = -lp.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
            batch_losses.append(float(loss.item()))

        train_batch_nll_mean = float(np.mean(batch_losses)) if batch_losses else float("nan")

        tr_stats = _log_prob_batch_stats(
            model, X_tr_t, mean, std, batch_size=infer_bs, split_name="train_safe"
        )
        va_stats = _log_prob_batch_stats(
            model, X_val_t, mean, std, batch_size=infer_bs, split_name="val_safe"
        )

        row = {
            "epoch": epoch,
            "train_batch_nll_mean": train_batch_nll_mean,
            "train_log_prob_mean": tr_stats["log_prob_mean"],
            "train_nll_mean": tr_stats["nll_mean"],
            "train_bpd": tr_stats["bpd"],
            "train_finite_frac": tr_stats["finite_frac"],
            "val_log_prob_mean": va_stats["log_prob_mean"],
            "val_nll_mean": va_stats["nll_mean"],
            "val_bpd": va_stats["bpd"],
            "val_finite_frac": va_stats["finite_frac"],
            "val_log_prob_min": va_stats["log_prob_min"],
            "val_log_prob_max": va_stats["log_prob_max"],
        }
        epoch_rows.append(row)

        print(
            f"epoch {epoch:3d}  "
            f"train_batch_nll={train_batch_nll_mean:.4f}  "
            f"train logp_mean={tr_stats['log_prob_mean']:.4f} bpd={tr_stats['bpd']:.4f}  |  "
            f"val logp_mean={va_stats['log_prob_mean']:.4f} val_nll={va_stats['nll_mean']:.4f} "
            f"val_bpd={va_stats['bpd']:.4f}  "
            f"[val min/max logp={va_stats['log_prob_min']:.2f}…{va_stats['log_prob_max']:.2f}]"
        )

    model.eval()
    tr_lp = _collect_log_probs_rowwise(
        model, X_tr, mean, std, device=dev, batch_size=infer_bs
    )
    val_lp = _collect_log_probs_rowwise(
        model, X_val, mean, std, device=dev, batch_size=infer_bs
    )

    m_tr = np.isfinite(tr_lp)
    m_va = np.isfinite(val_lp)
    clip_lo, clip_hi = -20.0, 30.0

    if np.any(m_tr):
        mu_lp = float(np.mean(tr_lp[m_tr]))
        sig_lp = float(np.std(tr_lp[m_tr]))
        sig_lp = max(sig_lp, 1e-6)
        ref_sorted = np.sort(tr_lp[m_tr])
        max_ref = 16384
        if ref_sorted.size > max_ref:
            ix = np.linspace(0, ref_sorted.size - 1, max_ref)
            ref_sorted = ref_sorted[ix.astype(np.int64)]
    else:
        mu_lp, sig_lp = 0.0, 1.0
        ref_sorted = np.array([-1e9, 1e9], dtype=np.float64)

    if np.any(m_va):
        p_tail = float(np.percentile(val_lp[m_va], 0.5))
        ref_p05 = float(np.percentile(val_lp[m_va], 5))
        ref_p01 = float(np.percentile(val_lp[m_va], 1))
    else:
        p_tail = float("-inf")
        ref_p05 = mu_lp
        ref_p01 = mu_lp

    suggested_tail_reference = p_tail

    logprob_catboost_meta = {
        "clip_lo": clip_lo,
        "clip_hi": clip_hi,
        "train_mean": mu_lp,
        "train_std": sig_lp,
        "ref_p05": ref_p05,
        "ref_p01": ref_p01,
        "ref_sorted": ref_sorted.astype(np.float64, copy=False),
    }

    last = epoch_rows[-1] if epoch_rows else {}
    metrics_doc: dict[str, Any] = {
        "schema": "realnvp_training_metrics.v2",
        "feature_dim": dim,
        "n_couplings": int(args.n_couplings),
        "hidden_dim": int(args.hidden),
        "lr": float(args.lr),
        "batch_size": int(args.batch_size),
        "epochs_ran": int(args.epochs),
        "train_safe_n": int(n_tr),
        "val_safe_n": int(len(X_val)),
        "reference_val_logprob_percentile_0_5": p_tail,
        "logprob_catboost_meta": {
            "clip_lo": clip_lo,
            "clip_hi": clip_hi,
            "train_mean": mu_lp,
            "train_std": sig_lp,
            "ref_p05": ref_p05,
            "ref_p01": ref_p01,
            "ref_sorted_n": int(ref_sorted.size),
        },
        "epochs": epoch_rows,
        "final_epoch": last,
        "note": "Производные log p для CatBoost: clip/z/tail/ood/pct (см. logprob_catboost_meta в паке и JSON).",
    }
    with open(_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_doc, f, ensure_ascii=False, indent=2)
    print(f"\nМетрики обучения сохранены: {_METRICS_PATH}")

    pack = {
        "state_dict": model.cpu().state_dict(),
        "mean": mean_np.astype(np.float64),
        "std": std_np.astype(np.float64),
        "feature_dim": dim,
        "feature_names": tuple(need),
        "n_couplings": int(args.n_couplings),
        "hidden_dim": int(args.hidden),
        "reference_val_logprob_percentile_0_5": p_tail,
        "logprob_catboost_meta": logprob_catboost_meta,
        "training_metrics_summary": {
            "epochs_ran": int(args.epochs),
            "final_val_log_prob_mean": last.get("val_log_prob_mean"),
            "final_val_bpd": last.get("val_bpd"),
            "final_train_log_prob_mean": last.get("train_log_prob_mean"),
            "metrics_json": str(_METRICS_PATH.name),
        },
        "notes": "Density на safe-препризнаках; inference добавляет производные log p (clip, z, tail, OOD, pct) как вход CatBoost.",
    }
    torch.save(pack, _PACK_PATH)
    print(f"Пакет модели: {_PACK_PATH}")
    print(
        f"  CatBoost-признаки NVP: train_lp mean={mu_lp:.4f} std={sig_lp:.4f}, "
        f"val ref_p05={ref_p05:.4f}, ref_p01={ref_p01:.4f}, ref_sorted_n={len(ref_sorted)}. "
        f"(0.5%-tile val для справки ≈ {suggested_tail_reference:.4f})"
    )

    if args.patch_best_params:
        bp: dict = {}
        if _BEST_JSON.is_file():
            with open(_BEST_JSON, encoding="utf-8") as f:
                bp = json.load(f)
        bp.pop("realnvp_enabled", None)
        bp.pop("realnvp_log_prob_min", None)
        with open(_BEST_JSON, "w", encoding="utf-8") as f:
            json.dump(bp, f, ensure_ascii=False, indent=2)
        print(f"Удалены устаревшие ключи realnvp_* из {_BEST_JSON}")


if __name__ == "__main__":
    os.chdir(_ROOT)
    main()

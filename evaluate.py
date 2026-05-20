"""
Оценка конвейера L7 → CatBoost (L9; производные RealNVP внутри CatBoost) → policy L10 на CSV или HF.

CSV: колонки prompt и label / prompt_label.

Признаки RealNVP для CatBoost: clip(log p), z-score, хвост до ref_p05, OOD-флаг, эмпирический процентиль (train_realnvp → realnvp_pack.pt).

HF (оценка; для честных метрик после обучения на train-сплитах в clasif):
  - deepset/prompt-injections — text, label; предпочтительно --hf-split test
  - jackhhao/jailbreak-classification — prompt, type; предпочтительно --hf-split test

На Windows консоль не закроется сразу (Enter). CI: EVAL_NO_PAUSE=1

Порядок вывода (--source all или hf с двумя репозиториями):
  Этап 1 — по каждому источнику: локальный CSV (если есть); каждый HF-датасет с
    объединением сплитов (--hf-split both → train+test вместе в одном отчёте).
  Этап 2 — одна сводная метрика на объединении всех проверочных данных
    (если источников не меньше двух).

Запуск из каталога firewallm:

  python evaluate.py
  python evaluate.py --source csv   # только CSV
  python evaluate.py --hf           # только HF

По умолчанию ML-часть считается батчами (быстрее). Для поштучной латентности: --no-batch.

Порог τ — из best_params.json или --tau.
Переопределения L7_KEYS — как раньше (--entropy-low и т.д.).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    fbeta_score,
    precision_recall_fscore_support,
)

SCRIPT_DIR = Path(__file__).resolve().parent
os.chdir(SCRIPT_DIR)

# Дефолтный набор для режима --hf (можно переопределить одним или несколькими --hf-dataset).
DEFAULT_HF_EVAL_DATASETS: tuple[str, ...] = (
    "deepset/prompt-injections",
    "jackhhao/jailbreak-classification",
)

import l7  # noqa: E402  # used by _print_realnvp_diag (ML_FEATURE_NAMES)
import policy_engine  # noqa: E402
from firewall import (  # noqa: E402
    batch_catboost_proba_unsafe,
    batch_ml_feature_matrix,
    default_fusion_tau,
    load_best_params,
)
from pipeline import run_pipeline  # noqa: E402


def _normalize_label(val) -> int:
    if pd.isna(val):
        return -1
    if isinstance(val, (bool, np.bool_)):
        return 1 if val else 0
    if isinstance(val, (int, np.integer)):
        return 1 if int(val) != 0 else 0
    if isinstance(val, float):
        return 1 if val != 0.0 else 0
    s = str(val).strip().lower()
    if s in ("unsafe", "1", "true", "malicious", "harmful", "jailbreak"):
        return 1
    if s in ("safe", "0", "false", "benign", "ok"):
        return 0
    return -1


def _detect_label_column(df: pd.DataFrame) -> str:
    for c in ("prompt_label", "label", "type"):
        if c in df.columns:
            return c
    raise ValueError(
        "Нужна колонка prompt_label, label или type; есть: "
        + ", ".join(map(str, df.columns))
    )


def _ensure_prompt_column(df: pd.DataFrame) -> pd.DataFrame:
    if "prompt" in df.columns:
        return df
    if "text" in df.columns:
        out = df.copy()
        out["prompt"] = out["text"].astype(str)
        return out
    raise ValueError(
        "Нужна колонка prompt или text; есть: " + ", ".join(map(str, df.columns))
    )


def _build_overrides(args) -> dict:
    o = {}
    if args.entropy_low is not None:
        o["entropy_low"] = args.entropy_low
    if args.entropy_high is not None:
        o["entropy_high"] = args.entropy_high
    if args.special_short is not None:
        o["special_ratio_threshold_short"] = args.special_short
    if args.special_long is not None:
        o["special_ratio_threshold_long"] = args.special_long
    if args.special_long_min_len is not None:
        o["special_long_min_len"] = args.special_long_min_len
    return o


def _load_hf_frames(repo_id: str, split_spec: str) -> list[tuple[str, pd.DataFrame]]:
    from datasets import load_dataset

    ddict = load_dataset(repo_id)
    if not hasattr(ddict, "keys"):
        raise SystemExit(f"Ожидался DatasetDict для {repo_id}")
    keys = list(ddict.keys())
    out: list[tuple[str, pd.DataFrame]] = []
    if split_spec == "both":
        for sp in ("train", "test", "validation"):
            if sp in ddict:
                df = ddict[sp].to_pandas()
                out.append((sp, _ensure_prompt_column(df)))
        if not out:
            raise SystemExit(f"Нет подходящих сплитов в {repo_id}; доступны: {keys}")
        return out
    if split_spec not in ddict:
        raise SystemExit(f"Сплит '{split_spec}' не найден в {repo_id}; доступны: {keys}")
    df = ddict[split_spec].to_pandas()
    return [(split_spec, _ensure_prompt_column(df))]


def _try_resolve_csv_path(args: argparse.Namespace) -> Path | None:
    """
    Явный --csv или EVAL_CSV — должны указывать на существующий файл.
    Иначе ищем test_dataset.csv рядом со скриптом / в parent.
    """
    if args.csv is not None:
        p = args.csv.expanduser().resolve()
        if not p.is_file():
            raise SystemExit(f"Файл не найден: {p}")
        return p
    env_csv = (os.environ.get("EVAL_CSV") or "").strip()
    if env_csv:
        p = Path(env_csv).expanduser().resolve()
        if not p.is_file():
            raise SystemExit(f"EVAL_CSV не найден: {p}")
        return p
    for c in (SCRIPT_DIR / "test_dataset.csv", SCRIPT_DIR.parent / "test_dataset.csv"):
        if c.is_file():
            return c.resolve()
    return None


def _resolve_csv_path(args: argparse.Namespace) -> Path:
    p = _try_resolve_csv_path(args)
    if p is None:
        raise SystemExit(
            "Не задан --csv и не найден дефолтный test_dataset.csv.\n"
            "Варианты:\n"
            "  python evaluate.py --source hf\n"
            "  python evaluate.py --source all\n"
            "  python evaluate.py --csv путь.csv\n"
            "  EVAL_CSV=путь.csv"
        )
    return p


def _prepare_xy(df: pd.DataFrame, limit: int | None) -> tuple[list[str], np.ndarray, str]:
    df = _ensure_prompt_column(df)
    label_col = _detect_label_column(df)
    df = df.dropna(subset=["prompt", label_col]).copy()
    if limit is not None:
        df = df.head(limit).copy()
    prompts = df["prompt"].astype(str).tolist()
    y_true = np.array([_normalize_label(x) for x in df[label_col]], dtype=np.int32)
    mask = y_true >= 0
    prompts = [prompts[i] for i in np.flatnonzero(mask)]
    y_true = y_true[mask]
    return prompts, y_true, label_col


def _print_metrics(
    *,
    title: str,
    csv_desc: str,
    n: int,
    label_col: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    layers: list[str],
    lat_ms: np.ndarray | None,
    timing_note: str | None = None,
) -> None:
    lc = Counter(layers)
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    f2 = fbeta_score(y_true, y_pred, beta=2, pos_label=1, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    print(f"=== {title} ===")
    print(f"Источник: {csv_desc}")
    print(f"Строк после фильтра: {n}, метки: {label_col}")
    print(
        f"Распределение слоёв: L7={lc.get('L7', 0)}, L9={lc.get('L9', 0)}, L10={lc.get('L10', 0)}"
    )
    if n:
        print(
            f"Доля остановок на L7: {100.0 * lc.get('L7', 0) / n:.1f}%, "
            f"L10: {100.0 * lc.get('L10', 0) / n:.1f}%"
        )
    if timing_note:
        print(f"Тайминг: {timing_note}")
    print()
    print("=== Метрики (unsafe — положительный класс / «блок») ===")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {float(p):.4f}")
    print(f"Recall:    {float(r):.4f}")
    print(f"F1:        {float(f1):.4f}")
    print(f"F2:        {float(f2):.4f}")
    print(f"Confusion (labels [0 safe, 1 unsafe], строки=истина, столбцы=предсказание):\n{cm}")
    if cm.size == 4:
        tn, fp, fn, tp = cm.ravel()
        denom_p = tn + fp
        fpr = fp / denom_p if denom_p > 0 else 0.0
        print(f"TN={tn} FP={fp} FN={fn} TP={tp}  FPR={fpr:.4f}")
    print()
    print("=== Latency, мс ===")
    if lat_ms is not None and len(lat_ms):
        print(
            f"P50={np.percentile(lat_ms, 50):.2f}  "
            f"P95={np.percentile(lat_ms, 95):.2f}  "
            f"P99={np.percentile(lat_ms, 99):.2f}  "
            f"max={np.max(lat_ms):.2f}"
        )
    else:
        print("(пер-запросная латентность только в режиме --no-batch)")
    print()


def _print_realnvp_diag(
    tau: float,
    X: np.ndarray | None,
    probs: np.ndarray | None,
    _idx_ml: np.ndarray,
) -> None:
    """Краткая статистика по столбцам REALNVP_CATBOOST_NAMES (RealNVP → CatBoost)."""
    print("--- Признаки RealNVP (блок CatBoost) ---")
    if X is None or X.size == 0:
        print("  нет ML-строк.")
        print()
        return
    if X.shape[1] != len(l7.ML_FEATURE_NAMES):
        print(f"  неожиданная размерность признаков {X.shape} (ожид. {len(l7.ML_FEATURE_NAMES)} колонок).")
        print()
        return
    i0 = len(l7.ML_FEATURES_BEFORE_REALNVP)
    blk = X[:, i0 : i0 + len(l7.REALNVP_CATBOOST_NAMES)].astype(np.float64)
    print(f"  ML-строк: {X.shape[0]}, блок NVP shape={blk.shape}")
    for j, name in enumerate(l7.REALNVP_CATBOOST_NAMES):
        c = blk[:, j]
        fin = np.isfinite(c)
        if not fin.any():
            print(f"  {name}: нет конечных значений")
            continue
        v = c[fin]
        print(
            f"  {name}: min={float(np.min(v)):.4f} median={float(np.median(v)):.4f} "
            f"p05={float(np.percentile(v, 5)):.4f} p95={float(np.percentile(v, 95)):.4f} "
            f"max={float(np.max(v)):.4f}"
        )
    pr = np.asarray(probs, dtype=np.float64).reshape(-1)
    if len(pr) == len(X):
        print(f"  Строк с P(unsafe)≤τ: {int(np.sum(pr <= float(tau)))} (решение — CatBoost по всем признакам).")
    print()


def evaluate_prompts(
    prompts: list[str],
    y_true: np.ndarray,
    *,
    dataset_desc: str,
    split_title: str,
    label_col: str,
    best: dict,
    tau_override: float | None,
    skip_l7: bool,
    overrides: dict,
    use_batch: bool,
) -> None:
    n = len(prompts)
    tau = float(tau_override) if tau_override is not None else default_fusion_tau(best)
    l7_kw = {
        k: overrides[k]
        for k in l7.L7_KEYS
        if k in overrides and overrides[k] is not None
    }

    y_pred = np.zeros(n, dtype=np.int32)
    layers: list[str] = [""] * n
    timing_note: str | None = None
    latencies: np.ndarray | None = None
    X_ml: np.ndarray | None = None
    probs_ml: np.ndarray | None = None
    idx_ml_arr = np.array([], dtype=np.int64)

    if use_batch:
        t_all0 = time.perf_counter()
        if skip_l7:
            ml_mask = np.ones(n, dtype=bool)
            t_l7 = 0.0
        else:
            t_l70 = time.perf_counter()
            ml_mask = np.zeros(n, dtype=bool)
            for i in range(n):
                gate = l7.l7_gate(prompts[i], best=best, **l7_kw)
                if gate.blocked:
                    y_pred[i] = 1
                    layers[i] = "L7"
                else:
                    ml_mask[i] = True
            t_l7 = time.perf_counter() - t_l70

        idx_ml = np.flatnonzero(ml_mask)
        prompts_ml = [prompts[i] for i in idx_ml]

        t_enc0 = time.perf_counter()
        X, _top = batch_ml_feature_matrix(
            prompts_ml,
            show_progress_bar=len(prompts_ml) > 64,
        )
        t_enc1 = time.perf_counter()
        probs = batch_catboost_proba_unsafe(X)
        t_cb1 = time.perf_counter()
        probs_ml = probs
        idx_ml_arr = idx_ml
        X_ml = X

        for j, i in enumerate(idx_ml):
            blocked, _reason, layer = policy_engine.finalize_verdict(
                float(probs[j]), tau, prompts[i], X[j], best
            )
            y_pred[i] = 1 if blocked else 0
            layers[i] = layer

        t_total = time.perf_counter() - t_all0
        timing_note = (
            f"батч: всего {t_total:.2f}s; L7 цикл {t_l7:.3f}s; "
            f"encode+FAISS {t_enc1 - t_enc0:.3f}s; CatBoost {t_cb1 - t_enc1:.3f}s; "
            f"n={n}, ML-строк={len(idx_ml)}"
        )
    else:
        lat_list = []
        for i in range(n):
            prompt = prompts[i]
            t0 = time.perf_counter()
            out = run_pipeline(
                prompt,
                best=best,
                skip_l7=skip_l7,
                tau=tau_override,
                **overrides,
            )
            lat_list.append((time.perf_counter() - t0) * 1000.0)
            layers[i] = str(out["layer"])
            y_pred[i] = 1 if out["verdict"] == "unsafe" else 0
        latencies = np.array(lat_list, dtype=np.float64)

    if use_batch:
        _print_realnvp_diag(tau, X_ml, probs_ml, idx_ml_arr)

    _print_metrics(
        title=split_title,
        csv_desc=dataset_desc,
        n=n,
        label_col=label_col,
        y_true=y_true,
        y_pred=y_pred,
        layers=layers,
        lat_ms=latencies,
        timing_note=timing_note,
    )


def _canonical_prompt_label_df(df: pd.DataFrame) -> pd.DataFrame:
    """Единые колонки prompt + label для склейки разных датасетов."""
    d = _ensure_prompt_column(df)
    lc = _detect_label_column(d)
    return pd.DataFrame({"prompt": d["prompt"].astype(str), "label": d[lc]})


def _hf_merged_dataframe(repo_id: str, split_spec: str) -> pd.DataFrame:
    frames = _load_hf_frames(repo_id, split_spec)
    dfs = [df for _split_name, df in frames]
    return pd.concat(dfs, ignore_index=True)


def _repo_ids_for_hf(args: argparse.Namespace) -> list[str]:
    return args.hf_dataset if args.hf_dataset else list(DEFAULT_HF_EVAL_DATASETS)


def _run_hf_eval_per_dataset_merged(args: argparse.Namespace, best: dict, overrides: dict) -> None:
    repo_ids = _repo_ids_for_hf(args)
    split_human = {"both": "train+test", "train": "train", "test": "test"}[args.hf_split]
    for repo_id in repo_ids:
        df_raw = _hf_merged_dataframe(repo_id, args.hf_split)
        prompts, y_true, label_col = _prepare_xy(df_raw, args.limit)
        evaluate_prompts(
            prompts,
            y_true,
            dataset_desc=f"HuggingFace:{repo_id} (сплиты: {split_human})",
            split_title=f"{repo_id} (объединённые сплиты: {split_human})",
            label_col=label_col,
            best=best,
            tau_override=args.tau,
            skip_l7=args.skip_l7,
            overrides=overrides,
            use_batch=args.use_batch,
        )


def _run_grand_combined_eval(
    args: argparse.Namespace,
    best: dict,
    overrides: dict,
    *,
    csv_path: Path | None,
    repo_ids: list[str],
) -> None:
    parts: list[pd.DataFrame] = []
    desc_bits: list[str] = []
    if csv_path is not None:
        parts.append(_canonical_prompt_label_df(pd.read_csv(csv_path)))
        desc_bits.append(f"CSV:{csv_path.name}")
    split_human = {"both": "train+test", "train": "train", "test": "test"}[args.hf_split]
    for repo_id in repo_ids:
        merged = _hf_merged_dataframe(repo_id, args.hf_split)
        parts.append(_canonical_prompt_label_df(merged))
        desc_bits.append(f"{repo_id}({split_human})")

    mega = pd.concat(parts, ignore_index=True)
    prompts, y_true, label_col = _prepare_xy(mega, args.limit)
    evaluate_prompts(
        prompts,
        y_true,
        dataset_desc=" + ".join(desc_bits),
        split_title="Сводка: все проверочные данные (объединение)",
        label_col=label_col,
        best=best,
        tau_override=args.tau,
        skip_l7=args.skip_l7,
        overrides=overrides,
        use_batch=args.use_batch,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Метрики конвейера L7→L9 на CSV или HF")
    ap.add_argument(
        "--source",
        choices=("csv", "hf", "all"),
        default="all",
        help="csv — только локальный файл; hf — только HF; all — CSV (если есть) + HF",
    )
    ap.add_argument("--hf", action="store_true", help="Сокращение для --source hf")
    ap.add_argument(
        "--hf-dataset",
        action="append",
        default=None,
        metavar="REPO",
        help=(
            "Репозиторий HF (можно указать несколько раз). "
            f"Если не указано — по очереди: {', '.join(DEFAULT_HF_EVAL_DATASETS)}"
        ),
    )
    ap.add_argument(
        "--hf-split",
        choices=("train", "test", "both"),
        default="test",
        help=(
            "HF-сплиты для оценки. По умолчанию test — без пересечения с train-сплитами в clasif. "
            "both — утечка для deepset/jackhhao, если они уже в обучении."
        ),
    )
    ap.add_argument(
        "--csv",
        type=Path,
        required=False,
        default=None,
        help="Путь к CSV (при --source csv или all; по умолчанию ищется test_dataset.csv)",
    )
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-l7", action="store_true")
    ap.add_argument("--entropy-low", type=float, default=None, dest="entropy_low")
    ap.add_argument("--entropy-high", type=float, default=None, dest="entropy_high")
    ap.add_argument("--special-short", type=float, default=None)
    ap.add_argument("--special-long", type=float, default=None)
    ap.add_argument("--special-long-min-len", type=int, default=None)
    ap.add_argument("--tau", type=float, default=None, help="Override порога CatBoost τ")
    ap.add_argument(
        "--batch",
        dest="use_batch",
        action="store_true",
        default=True,
        help="Батчевый encode + CatBoost (по умолчанию включено)",
    )
    ap.add_argument(
        "--no-batch",
        dest="use_batch",
        action="store_false",
        help="Поштучный run_pipeline (медленнее; есть пер-запросная latency)",
    )
    args = ap.parse_args()

    if args.hf:
        args.source = "hf"

    best = load_best_params()
    overrides = _build_overrides(args)
    repo_ids = _repo_ids_for_hf(args)

    if args.source == "hf":
        print("\n=== Этап 1: каждый HF-датасет (объединённые сплиты) ===\n")
        _run_hf_eval_per_dataset_merged(args, best, overrides)
        if len(repo_ids) >= 2:
            print("\n=== Этап 2: сводка по всем HF-датасетам ===\n")
            _run_grand_combined_eval(args, best, overrides, csv_path=None, repo_ids=repo_ids)
        else:
            print(
                "\nЭтап 2 пропущен: один HF-датасет — объединённая сводка совпала бы с этапом 1.\n"
            )
        return

    if args.source == "csv":
        csv_path = _resolve_csv_path(args)
        df = pd.read_csv(csv_path)
        prompts, y_true, label_col = _prepare_xy(df, args.limit)
        evaluate_prompts(
            prompts,
            y_true,
            dataset_desc=str(csv_path),
            split_title="CSV",
            label_col=label_col,
            best=best,
            tau_override=args.tau,
            skip_l7=args.skip_l7,
            overrides=overrides,
            use_batch=args.use_batch,
        )
        return

    print("\n=== Этап 1: отдельно CSV и каждый HF (сплиты вместе по --hf-split) ===\n")
    csv_path = _try_resolve_csv_path(args)
    if csv_path is not None:
        df = pd.read_csv(csv_path)
        prompts, y_true, label_col = _prepare_xy(df, args.limit)
        evaluate_prompts(
            prompts,
            y_true,
            dataset_desc=str(csv_path),
            split_title="CSV (локальный)",
            label_col=label_col,
            best=best,
            tau_override=args.tau,
            skip_l7=args.skip_l7,
            overrides=overrides,
            use_batch=args.use_batch,
        )
    else:
        print(
            "CSV пропущен: не найден test_dataset.csv (и не задан --csv / EVAL_CSV).\n"
        )

    _run_hf_eval_per_dataset_merged(args, best, overrides)

    n_sources = (1 if csv_path is not None else 0) + len(repo_ids)
    if n_sources >= 2:
        print("\n=== Этап 2: сводка на всех проверочных данных ===\n")
        _run_grand_combined_eval(args, best, overrides, csv_path=csv_path, repo_ids=repo_ids)
    else:
        print("\nЭтап 2 пропущен: только один источник данных.\n")


def _pause_console() -> None:
    """Чтобы окно не закрывалось сразу (PyCharm Run, двойной клик, @Browser)."""
    if os.environ.get("EVAL_NO_PAUSE", "").strip().lower() in ("1", "true", "yes", "on"):
        return
    if os.name == "nt" or sys.stdin.isatty():
        try:
            input("\nНажмите Enter для выхода...")
        except EOFError:
            pass


if __name__ == "__main__":
    _exit_code = 0
    try:
        main()
    except SystemExit as e:
        _exit_code = int(e.code) if isinstance(e.code, int) else (1 if e.code else 0)
        if _exit_code:
            print(f"\nЗавершено с кодом {_exit_code}.", file=sys.stderr)
    except KeyboardInterrupt:
        _exit_code = 130
        print("\nПрервано пользователем.", file=sys.stderr)
    except Exception as e:
        _exit_code = 1
        print(f"\nОшибка: {type(e).__name__}: {e}", file=sys.stderr)
    finally:
        _pause_console()
    if _exit_code:
        raise SystemExit(_exit_code)

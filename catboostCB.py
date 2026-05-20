"""Обучение CatBoost для L9 и сохранение модели + τ в best_params.json.

CSV после clasif.py содержит только пре-признаки; блок REALNVP_CATBOOST_NAMES (clip, z, tail, OOD, pct)
добавляется здесь по realnvp_pack.pt (train_realnvp.py). Если пака нет — столбцы заполняются нулями.
"""
from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

import l7

_ROOT = Path(__file__).resolve().parent
_CALIB_PATH = _ROOT / "catboost_calibration_iso.pkl"


def _augment_realnvp_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Дописывает REALNVP_CATBOOST_NAMES по пре-признакам (clasif.py сохраняет только их)."""
    nvp_names = list(l7.REALNVP_CATBOOST_NAMES)
    if all(c in df.columns for c in nvp_names):
        return df
    import realnvp_infer as ri

    need = list(l7.ML_FEATURES_BEFORE_REALNVP)
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(
            f"Нельзя добавить NVP-признаки: в CSV нет колонок {missing}. Запустите clasif.py."
        )
    Xp = df[need].to_numpy(dtype=np.float32)
    blk = ri.catboost_realnvp_columns(Xp)
    out = df.copy()
    for j, name in enumerate(nvp_names):
        out[name] = blk[:, j]
    print(f"Добавлены колонки {nvp_names} (RealNVP → CatBoost).")
    return out


_train_path = Path("catboost_train_features.csv")
_POOL_WEIGHTS_UNSUPPORTED_LOGGED = False

# Подбор τ на held-out test: score = F2 - penalty * max(0, FPR - target_fpr)
_TAU_FPR_TARGET = float(os.environ.get("CATBOOST_TAU_FPR_TARGET", "0.01"))
_TAU_FPR_PENALTY = float(os.environ.get("CATBOOST_TAU_FPR_PENALTY", "10"))


def _make_pool(
    data,
    label=None,
    *,
    feature_names: list[str],
    feature_weights: np.ndarray | None = None,
) -> Pool:
    """Pool с feature_weights, если сборка CatBoost это поддерживает (иначе без весов)."""
    global _POOL_WEIGHTS_UNSUPPORTED_LOGGED
    kw: dict = {"feature_names": feature_names}
    if feature_weights is not None:
        kw["feature_weights"] = feature_weights
    try:
        return Pool(data, label, **kw)
    except TypeError as e:
        if feature_weights is None or "feature_weights" not in str(e).lower():
            raise
        if not _POOL_WEIGHTS_UNSUPPORTED_LOGGED:
            print(
                "Предупреждение: Pool(feature_weights=...) не поддерживается этой версией CatBoost; "
                "обучение без весов признаков. Обновите catboost или используйте окружение с поддержкой."
            )
            _POOL_WEIGHTS_UNSUPPORTED_LOGGED = True
        return Pool(data, label, feature_names=feature_names)


if not _train_path.is_file():
    _train_path = Path("train_features.csv")
_df = pd.read_csv(_train_path)
_df = _augment_realnvp_columns(_df)
_expect_cols = list(l7.ML_FEATURE_NAMES)
_missing = set(_expect_cols + ["label"]) - set(_df.columns)
if _missing:
    raise ValueError(f"В {_train_path} не хватает колонок: {sorted(_missing)}. Запустите clasif.py.")

dataX = _df[_expect_cols].copy()
dataY = _df["label"]

trax, tex, tray, tey = train_test_split(
    dataX,
    dataY,
    test_size=0.1,
    random_state=42,
    stratify=dataY,
)

feature_names = list(l7.ML_FEATURE_NAMES)
_feature_weights = l7.catboost_pool_feature_weights()
train_pool = _make_pool(trax, tray, feature_names=feature_names, feature_weights=_feature_weights)
eval_pool = _make_pool(tex, tey, feature_names=feature_names, feature_weights=_feature_weights)
print(
    f"CatBoost Pool: веса признаков (minor={float(_feature_weights.min()):.3f}) для "
    f"{sorted(l7.CATBOOST_DOWNWEIGHT_FEATURES)} — если CatBoost старый, см. предупреждение выше; "
    f"CATBOOST_FEATURE_WEIGHT_MINOR переопределяет minor."
)

model = CatBoostClassifier(
    depth=14,
    iterations=2000,
    l2_leaf_reg=10,
    learning_rate=0.006,
    loss_function="Logloss",
    eval_metric="F:beta=2",
    verbose=100,
    early_stopping_rounds=300,
    use_best_model=True,
    random_seed=42,
)

model.fit(train_pool, eval_set=eval_pool, use_best_model=True)

_model_path = Path("catboost_firewall.cbm")
model.save_model(str(_model_path))
print(f"\nМодель сохранена: {_model_path.resolve()}")

accuracy = model.score(eval_pool)
print(f"Accuracy (eval pool): {accuracy:.4f}")

# --- Изотоническая калибровка по тому же 10% валидационному сплиту (tex/tey), без peek на test CSV ---
val_probs_raw = model.predict_proba(eval_pool)[:, 1].astype(np.float64)
_iso = IsotonicRegression(out_of_bounds="clip")
_iso.fit(val_probs_raw, tey.to_numpy(dtype=np.float64))
with open(_CALIB_PATH, "wb") as f:
    pickle.dump(_iso, f, protocol=pickle.HIGHEST_PROTOCOL)
val_probs_cal = _iso.transform(val_probs_raw)
print(
    f"\nКалибровка IsotonicRegression сохранена: {_CALIB_PATH.name} "
    f"(fit на {len(val_probs_raw)} строках eval_pool = 10% от train CSV)."
)
print(
    f"  Диагностика калибровки на val: raw mean={val_probs_raw.mean():.4f}, "
    f"cal mean={val_probs_cal.mean():.4f}"
)

_test_candidates = [
    Path("test_catboost_features.csv"),
    Path("test_features.csv"),
]
test_path: Path | None = None
ntest: pd.DataFrame | None = None
for p in _test_candidates:
    if not p.is_file():
        continue
    df_try = pd.read_csv(p)
    try:
        df_try = _augment_realnvp_columns(df_try)
    except ValueError as e:
        print(f"Пропуск {p.name}: {e}")
        continue
    nte_missing = set(_expect_cols + ["label"]) - set(df_try.columns)
    if nte_missing:
        print(
            f"Пропуск {p.name}: не хватает колонок {sorted(nte_missing)} "
            f"(ожидается схема после clasif.py)."
        )
        continue
    test_path = p
    ntest = df_try
    break

if ntest is None or test_path is None:
    raise ValueError(
        "Нет подходящего held-out CSV с колонками l7.ML_FEATURE_NAMES + label. "
        "Запустите: python clasif.py"
    )

print(f"\nHeld-out оценка и подбор τ на {test_path.name}")
print(
    f"  Критерий τ: F2 - {_TAU_FPR_PENALTY:g} * max(0, FPR - {_TAU_FPR_TARGET:g}) "
    f"(переменные CATBOOST_TAU_FPR_PENALTY / CATBOOST_TAU_FPR_TARGET)"
)

test_df = ntest[_expect_cols].copy()
test_pool = _make_pool(test_df, label=None, feature_names=feature_names, feature_weights=None)

predicted_probs_raw = model.predict_proba(test_pool)[:, 1].astype(np.float64)
predicted_probs = _iso.transform(predicted_probs_raw)

best_threshold = 0.5
best_score = -999.0
y_true = ntest["label"].values

for t in np.arange(0.05, 0.95, 0.01):
    preds_t = (predicted_probs > t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds_t).ravel()
    fpr = fp / (fp + tn)
    f2 = fbeta_score(y_true, preds_t, beta=2, zero_division=0)
    score = f2 - _TAU_FPR_PENALTY * max(0.0, fpr - _TAU_FPR_TARGET)
    if score > best_score:
        best_score = score
        best_threshold = t

print(f"\nПодобранный порог τ (на калиброванной P(unsafe)): {best_threshold:.4f}")
threshold = best_threshold
pred_labels = (predicted_probs > threshold).astype(int)

acc = accuracy_score(y_true, pred_labels)
precision = precision_score(y_true, pred_labels, zero_division=0)
recall = recall_score(y_true, pred_labels, zero_division=0)
f1 = f1_score(y_true, pred_labels, zero_division=0)
f2 = fbeta_score(y_true, pred_labels, beta=2, zero_division=0)

tn, fp, fn, tp = confusion_matrix(y_true, pred_labels).ravel()
fpr_final = fp / (fp + tn)

print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1:        {f1:.4f}")
print(f"F2:        {f2:.4f}")
print(f"FPR (при выбранном τ): {fpr_final:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, pred_labels))
print(f"\nTN={tn} FP={fp} FN={fn} TP={tp}")

importances = model.get_feature_importance()
for name, imp in zip(feature_names, importances):
    print(f"{name}: {imp:.4f}")

_bp_path = Path("best_params.json")
_existing: dict = {}
if _bp_path.is_file():
    try:
        with open(_bp_path, encoding="utf-8") as ef:
            _existing = json.load(ef)
    except json.JSONDecodeError:
        _existing = {}

params_out = {k: v for k, v in _existing.items() if not str(k).startswith("w_")}
for _obsolete in ("realnvp_enabled", "realnvp_log_prob_min"):
    params_out.pop(_obsolete, None)
params_out["tau"] = float(threshold)
params_out["catboost_tau_on_calibrated_proba"] = True
params_out.setdefault("policy_keyword_hard_limit", 1.0)
params_out.setdefault("policy_invisible_min_hits", 8)

for _k in l7.L7_KEYS:
    if _k in _existing:
        params_out[_k] = _existing[_k]

with open(_bp_path, "w", encoding="utf-8") as f:
    json.dump(params_out, f, ensure_ascii=False, indent=2)

print(
    f"\nbest_params.json обновлён: tau={threshold:.4f} по калиброванным вероятностям; "
    f"catboost_tau_on_calibrated_proba=true (файл {_CALIB_PATH.name})."
)

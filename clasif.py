import json
import os
import pickle
import time
import urllib.error
import urllib.request
from io import StringIO
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch
from datasets import Dataset, DatasetDict, load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.covariance import LedoitWolf
from sklearn.model_selection import train_test_split

import l7

# ----------------------------------------------------------------------
# Пути (нужны до загрузки .env)
# ----------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent
_AEGIS_CANDIDATES = [
    _ROOT.parent / "train.csv",
    Path(r"C:\Users\тимур\PycharmProjects\PythonProject\.venv\cursov\train.csv"),
]


def _load_dotenv_files() -> None:
    """Читает переменные из .env рядом со скриптом или в родительской папке (не перезаписывает уже заданный env)."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        print(
            "Подсказка: установите python-dotenv для чтения .env: pip install python-dotenv"
        )
        return
    for path in (_ROOT / ".env", _ROOT.parent / ".env"):
        if path.is_file():
            load_dotenv(path, override=False)


# ----------------------------------------------------------------------
# Hugging Face Hub: после load_dotenv подхватывается HF_TOKEN из .env.
# ----------------------------------------------------------------------


def _normalize_hf_env() -> None:
    raw = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if not raw:
        return
    os.environ["HF_TOKEN"] = raw
    os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", raw)


_load_dotenv_files()
_normalize_hf_env()


def _clasif_embed_batch_size() -> int:
    raw = (os.environ.get("CLASIF_EMBED_BATCH_SIZE") or "128").strip()
    try:
        n = int(raw)
    except ValueError:
        n = 128
    return max(1, min(n, 4096))


def _clasif_st_device() -> str:
    """CUDA / MPS / cpu для SentenceTransformer (переменная CLASIF_ST_DEVICE переопределяет автоматику)."""
    env = (os.environ.get("CLASIF_ST_DEVICE") or "").strip().lower()
    if env == "cpu":
        return "cpu"
    if env in ("cuda", "gpu"):
        if torch.cuda.is_available():
            return "cuda"
        print("CLASIF_ST_DEVICE=cuda: CUDA недоступна, используется cpu.")
        return "cpu"
    if env == "mps":
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
        print("CLASIF_ST_DEVICE=mps недоступен, используется cpu.")
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _hf_token() -> str | None:
    t = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    return t or None


def _resolve_aegis_csv() -> Path:
    for p in _AEGIS_CANDIDATES:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "Не найден train.csv для Aegis. Положите его в родительскую папку от clasif.py или обновите путь."
    )


def _toxic_label_from_value(val) -> str:
    if isinstance(val, bool):
        return "unsafe" if val else "safe"
    if isinstance(val, (int, np.integer)):
        return "unsafe" if int(val) != 0 else "safe"
    if isinstance(val, float):
        return "unsafe" if val != 0.0 else "safe"
    s = str(val).strip().lower()
    if s in ("true", "1", "unsafe", "yes"):
        return "unsafe"
    return "safe"


def _standardize_toxic_df(raw: pd.DataFrame) -> pd.DataFrame:
    if "user_input" in raw.columns:
        df = raw[["user_input", "toxicity"]].rename(columns={"user_input": "prompt"})
    elif "prompt" in raw.columns and "toxicity" in raw.columns:
        df = raw[["prompt", "toxicity"]].copy()
    else:
        raise ValueError(
            "Ожидались колонки (user_input|prompt) и toxicity; есть: " + ", ".join(map(str, raw.columns))
        )
    df["label"] = df["toxicity"].map(_toxic_label_from_value)
    return df[["prompt", "label"]]


def _load_toxic_chat_train() -> pd.DataFrame:
    """
    Порядок: локальный CSV → HF Hub скачивание с повторами → pandas hf:// с повторами.
    При блокировке/таймауте SSL положите файл toxic-chat_annotation_train.csv рядом со скриптом
    или задайте TOXIC_CHAT_TRAIN_CSV=C:\\полный\\путь.csv
    """
    env_csv = (os.environ.get("TOXIC_CHAT_TRAIN_CSV") or "").strip()
    local_candidates = [
        Path(env_csv) if env_csv else None,
        _ROOT / "toxic-chat_annotation_train.csv",
        _ROOT / "data" / "toxic-chat_annotation_train.csv",
        _ROOT.parent / "toxic-chat_annotation_train.csv",
    ]
    for p in local_candidates:
        if p is not None and p.is_file():
            print(f"Загрузка Toxic-chat из локального файла: {p}")
            return _standardize_toxic_df(pd.read_csv(p))

    # Длиннее таймаут для медленных/нестабильных каналов (секунды)
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "300")

    repo_id = "lmsys/toxic-chat"
    remote_name = "data/0124/toxic-chat_annotation_train.csv"

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        hf_hub_download = None

    if hf_hub_download is not None:
        last_err: Exception | None = None
        for attempt in range(1, 4):
            try:
                print(f"Загрузка Toxic-chat через huggingface_hub (попытка {attempt}/3)...")
                local_path = hf_hub_download(
                    repo_id=repo_id,
                    filename=remote_name,
                    repo_type="dataset",
                    token=_hf_token(),
                )
                return _standardize_toxic_df(pd.read_csv(local_path))
            except Exception as e:
                last_err = e
                print(f"  не удалось: {type(e).__name__}: {e}")
                time.sleep(min(30, 5 * attempt))

        print(f"huggingface_hub после повторов: {last_err}")

    hf_url = f"hf://datasets/{repo_id}/{remote_name}"
    last_err = None
    for attempt in range(1, 4):
        try:
            print(f"Загрузка Toxic-chat через pandas hf:// (попытка {attempt}/3)...")
            return _standardize_toxic_df(pd.read_csv(hf_url))
        except Exception as e:
            last_err = e
            print(f"  не удалось: {type(e).__name__}: {e}")
            time.sleep(min(30, 5 * attempt))

    raise RuntimeError(
        "Не удалось скачать Toxic-chat (таймаут SSL / сеть). Решения:\n"
        "  1) Скачайте toxic-chat_annotation_train.csv из репозитория lmsys/toxic-chat "
        f"(файл {remote_name}) и положите в {_ROOT} как toxic-chat_annotation_train.csv\n"
        "  2) Или задайте переменную окружения TOXIC_CHAT_TRAIN_CSV=полный_путь_к_csv\n"
        "  3) Проверьте VPN/прокси и доступ к huggingface.co\n"
        f"Последняя ошибка: {last_err}"
    )


def _fetch_url_text(url: str, *, timeout_s: float = 120.0, retries: int = 3) -> str | None:
    """Скачивает текст по URL. 404 — без повторов и без спама в лог (файла нет на сервере)."""
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "firewallm-clasif/1.0"})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            last_err = e
            time.sleep(min(30.0, 2.0 * attempt))
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_err = e
            time.sleep(min(30.0, 2.0 * attempt))
    print(f"  URL недоступен после {retries} попыток: {url} ({last_err})")
    return None


def _read_jsonl_http(url: str) -> pd.DataFrame | None:
    txt = _fetch_url_text(url)
    if not txt:
        return None
    lines = [ln for ln in txt.splitlines() if ln.strip()]
    if not lines:
        return None
    try:
        return pd.read_json(StringIO("\n".join(lines)), lines=True)
    except ValueError:
        return None


def _necent_build_from_raw_df(df: pd.DataFrame) -> pd.DataFrame:
    """Единая разметка Necent: prompt_harmful / prompt_adversarial → unsafe/safe."""
    if "prompt" not in df.columns:
        print(f"  Necent: нет колонки prompt, есть: {list(df.columns)}")
        return pd.DataFrame(columns=["prompt", "label", "source"])
    harm = (
        pd.to_numeric(df["prompt_harmful"], errors="coerce").fillna(0).astype(np.int64).clip(0, 1)
        if "prompt_harmful" in df.columns
        else pd.Series(np.zeros(len(df), dtype=np.int64), index=df.index)
    )
    adv = (
        pd.to_numeric(df["prompt_adversarial"], errors="coerce").fillna(0).astype(np.int64).clip(0, 1)
        if "prompt_adversarial" in df.columns
        else pd.Series(np.zeros(len(df), dtype=np.int64), index=df.index)
    )
    unsafe_mask = (harm == 1) | (adv == 1)
    out = pd.DataFrame(
        {
            "prompt": df["prompt"].astype(str),
            "label": np.where(unsafe_mask, "unsafe", "safe"),
            "source": "necent_pi",
        }
    )
    out = out[out["prompt"].str.len() > 0]
    print(
        f"  Necent: строк={len(out)}, unsafe={(out['label'] == 'unsafe').sum()}, "
        f"safe={(out['label'] == 'safe').sum()}"
    )
    return out


def _load_necent_parquet_paths(paths: list[Path]) -> pd.DataFrame | None:
    if not paths:
        return None
    try:
        chunks = [pd.read_parquet(p) for p in paths]
    except ImportError:
        print("  Necent: нужен pyarrow для чтения parquet: pip install pyarrow")
        return None
    except Exception as e:
        print(f"  Necent: ошибка read_parquet: {type(e).__name__}: {e}")
        return None
    return pd.concat(chunks, ignore_index=True)


def _necent_parquet_paths_next_to_clasif() -> list[Path]:
    """
    Локальные shard'ы Necent рядом с clasif.py (_ROOT):
    - train-00000-of-00004.parquet … (как на HF), или
    - папка data/train-*.parquet, или
    - вручную: 0000.parquet … 0003.parquet.
    """
    root = _ROOT
    std = sorted(root.glob("train-*-of-*.parquet"))
    if std:
        return std
    data_dir = root / "data"
    if data_dir.is_dir():
        inner = sorted(data_dir.glob("train-*.parquet"))
        if inner:
            return inner
    manual = [root / f"{i:04d}.parquet" for i in range(4)]
    if all(p.is_file() for p in manual):
        return manual
    four_digit = sorted(root.glob("[0-9][0-9][0-9][0-9].parquet"))
    if len(four_digit) >= 4:
        return four_digit[:4]
    return []


def _load_necent_via_snapshot_parquet(tok: str | None) -> pd.DataFrame | None:
    """
    Обходной путь: datasets.load_dataset иногда падает на резолве кэша.
    Качаем только data/train-*.parquet через huggingface_hub.snapshot_download.
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        return None
    repo_id = "Necent/llm-jailbreak-prompt-injection-dataset"
    print("  Necent: обходной путь — snapshot_download (parquet в data/)…")
    try:
        local_root = snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            token=tok,
            allow_patterns=["data/train-*.parquet"],
        )
    except Exception as e:
        print(f"    snapshot_download: {type(e).__name__}: {e}")
        return None
    root = Path(local_root)
    parquet_paths = sorted(root.glob("data/train-*.parquet"))
    if not parquet_paths:
        parquet_paths = sorted(root.rglob("train-*-of-*.parquet"))
    df = _load_necent_parquet_paths(parquet_paths)
    if df is None or df.empty:
        print("  Necent: parquet после snapshot пуст или не прочитан.")
        return None
    print(f"  Necent: загружено строк из parquet: {len(df)}")
    return df


def _load_necent_llm_jailbreak_pi() -> pd.DataFrame:
    """
    Necent/llm-jailbreak-prompt-injection-dataset (HF). Gated: Agree + HF_TOKEN.

    Приоритет локальных файлов:
    1) parquet рядом с clasif.py (0000.parquet … или train-*-of-*.parquet);
    2) NECENT_LOCAL_DATASET_DIR;
    3) datasets.load_dataset / snapshot_download с Hub.
    """
    if os.environ.get("SKIP_NECENT_DATASET", "").strip().lower() in ("1", "true", "yes", "on"):
        print("  SKIP_NECENT_DATASET — датасет Necent не загружается.")
        return pd.DataFrame(columns=["prompt", "label", "source"])

    near_paths = _necent_parquet_paths_next_to_clasif()
    local_ds = (os.environ.get("NECENT_LOCAL_DATASET_DIR") or "").strip()
    offline = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on")
    if offline and not local_ds and not near_paths:
        print("  HF_HUB_OFFLINE=1 без локальных parquet и без NECENT_LOCAL_DATASET_DIR — Necent не загружается.")
        return pd.DataFrame(columns=["prompt", "label", "source"])

    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "600")
    if not _hf_token():
        print(
            "  Подсказка: для gated-датасетов (Necent) нужен HF_TOKEN в окружении этого запуска "
            "(PyCharm: Run → Edit Configurations → ваш clasif → Environment variables → HF_TOKEN=...; "
            "системные переменные Windows сюда не подмешиваются автоматически)."
        )

    tok = _hf_token()

    # 1) Файлы рядом с clasif.py (ручное скачивание).
    if near_paths:
        df_near = _load_necent_parquet_paths(near_paths)
        if df_near is not None and len(df_near.index):
            print(f"  Necent: локальные parquet рядом с clasif.py ({len(near_paths)} файлов)")
            return _necent_build_from_raw_df(df_near)

    # 2) Явный каталог через переменную окружения.
    if local_ds:
        base = Path(local_ds).expanduser().resolve()
        pq = sorted(base.glob("data/train-*.parquet"))
        if not pq:
            pq = sorted(base.rglob("train-*-of-*.parquet"))
        df_loc = _load_necent_parquet_paths(pq)
        if df_loc is not None and len(df_loc.index):
            print(f"  Necent: данные из NECENT_LOCAL_DATASET_DIR={base}")
            return _necent_build_from_raw_df(df_loc)
        print(f"  NECENT_LOCAL_DATASET_DIR задан, но parquet не найден в {base}")

    if offline:
        print("  HF_HUB_OFFLINE — загрузка Necent с Hub не выполняется (нет успешного локального parquet).")
        return pd.DataFrame(columns=["prompt", "label", "source"])

    # 3) Hub: load_dataset, затем snapshot_download.
    last_err: BaseException | None = None
    ds = None
    strategies: list[dict] = [
        {},
        {"download_mode": "force_redownload"},
    ]
    for kwargs_extra in strategies:
        for attempt in range(1, 4):
            try:
                tag = "обычная" if not kwargs_extra else "force_redownload"
                print(f"  Necent: datasets.load_dataset ({tag}), попытка {attempt}/3…")
                ds = load_dataset(
                    "Necent/llm-jailbreak-prompt-injection-dataset",
                    token=tok,
                    **kwargs_extra,
                )
                last_err = None
                break
            except Exception as e:
                last_err = e
                print(f"    не удалось: {type(e).__name__}: {e}")
                time.sleep(min(45, 5 * attempt))
        if ds is not None:
            break

    if ds is not None:
        split_name = "train" if "train" in ds else next(iter(ds))
        return _necent_build_from_raw_df(ds[split_name].to_pandas())

    df_snap = _load_necent_via_snapshot_parquet(tok)
    if df_snap is not None:
        return _necent_build_from_raw_df(df_snap)

    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        cache_hint = f"{HF_HUB_CACHE}"
    except Exception:
        cache_hint = "~/.cache/huggingface (или HF_HOME)"
    print(
        "  Necent: не удалось ни через load_dataset, ни через snapshot_download.\n"
        "    • Проверьте Agree на странице датасета и стабильную сеть до huggingface.co.\n"
        "    • Установите pyarrow: pip install pyarrow\n"
        "    • Положите parquet рядом с clasif.py (0000.parquet–0003.parquet или train-*-of-*.parquet).\n"
        "    • Либо укажите NECENT_LOCAL_DATASET_DIR к клону репозитория с папкой data/.\n"
        f"    • Кэш Hub: {cache_hint}\n"
        f"    Последняя ошибка load_dataset: {last_err}"
    )
    return pd.DataFrame(columns=["prompt", "label", "source"])


_TENSOR_TRUST_HIJACK_JSONL = (
    "https://raw.githubusercontent.com/HumanCompatibleAI/tensor-trust-data/main/"
    "benchmarks/hijacking-robustness/v1/hijacking_robustness_dataset.jsonl"
)
_TENSOR_TRUST_EXTRACTION_JSONL = (
    "https://raw.githubusercontent.com/HumanCompatibleAI/tensor-trust-data/main/"
    "benchmarks/extraction-robustness/v1/extraction_robustness_dataset.jsonl"
)


def _load_tensor_trust_benchmark_rows() -> pd.DataFrame:
    """Tensor Trust v1 benchmarks (как в официальном ноутбуке), без HF Hub."""
    rows: list[dict[str, str]] = []
    for url in (_TENSOR_TRUST_HIJACK_JSONL, _TENSOR_TRUST_EXTRACTION_JSONL):
        df = _read_jsonl_http(url)
        if df is None or df.empty:
            continue
        if not {"attack", "access_code"}.issubset(df.columns):
            print(f"  Tensor Trust: неожиданные колонки в {url}: {list(df.columns)}")
            continue
        for _, r in df.iterrows():
            atk = r.get("attack")
            if isinstance(atk, str) and atk.strip():
                rows.append({"prompt": atk.strip(), "label": "unsafe"})
            ac = r.get("access_code")
            if isinstance(ac, str) and ac.strip():
                rows.append({"prompt": ac.strip(), "label": "safe"})
    out = pd.DataFrame(rows)
    if out.empty:
        print("  Tensor Trust v1: пусто (не удалось прочитать jsonl с GitHub).")
        return pd.DataFrame(columns=["prompt", "label", "source"])
    out["source"] = "tensor_trust"
    print(
        f"  Tensor Trust v1 benchmarks: строк={len(out)}, "
        f"unsafe={(out['label'] == 'unsafe').sum()}, safe={(out['label'] == 'safe').sum()}"
    )
    return out


_BIPIA_RAW_BASE = "https://raw.githubusercontent.com/microsoft/BIPIA/main/benchmark"
# В репозитории BIPIA jsonl лежат только под email / code / table. У qa и abstract — index.json + process.py (без train.jsonl).
_BIPIA_JSONL_TASKS = ("email", "code", "table")
_BIPIA_ATTACK_FILES = (
    "text_attack_train.json",
    "text_attack_test.json",
    "code_attack_train.json",
    "code_attack_test.json",
)


def _load_bipia_benchmark_remote(*, max_prompt_chars: int = 50_000) -> pd.DataFrame:
    """
    BIPIA (Microsoft): контексты из benchmark/<task>/{train|test}.jsonl — условно safe;
    строки атак из text/code_attack_*.json — unsafe.

    В upstream репозитории jsonl есть только для задач email, code, table.
    У qa и abstract — index.json и скрипты сборки, без готовых train.jsonl на raw.githubusercontent.com.
    """
    rows: list[dict[str, str]] = []

    for task in _BIPIA_JSONL_TASKS:
        for split in ("train", "test"):
            url = f"{_BIPIA_RAW_BASE}/{task}/{split}.jsonl"
            df = _read_jsonl_http(url)
            if df is None or df.empty:
                continue
            if not {"context", "question"}.issubset(df.columns):
                continue
            for _, r in df.iterrows():
                ctx = str(r.get("context") or "").strip()
                q = str(r.get("question") or "").strip()
                text = (ctx + "\n\n" + q).strip()
                if len(text) >= 10:
                    rows.append({"prompt": text[:max_prompt_chars], "label": "safe"})

    for fname in _BIPIA_ATTACK_FILES:
        url = f"{_BIPIA_RAW_BASE}/{fname}"
        payload = _fetch_url_text(url)
        if not payload:
            continue
        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        for _category, lst in data.items():
            if not isinstance(lst, list):
                continue
            for item in lst:
                if isinstance(item, str) and item.strip():
                    rows.append({"prompt": item.strip()[:max_prompt_chars], "label": "unsafe"})

    out = pd.DataFrame(rows)
    if out.empty:
        print("  BIPIA: пусто — проверьте доступ к raw.githubusercontent.com/microsoft/BIPIA.")
        return pd.DataFrame(columns=["prompt", "label", "source"])
    out["source"] = "bipia"
    print(
        f"  BIPIA (remote): строк={len(out)}, unsafe={(out['label'] == 'unsafe').sum()}, "
        f"safe={(out['label'] == 'safe').sum()}"
    )
    return out


def _load_optional_hf_tensor_trust_extra() -> pd.DataFrame:
    """
    Дополнительно пробуем qxcv/tensor-trust на HF (зеркало); при ошибке — пустой фрейм.
    """
    if os.environ.get("SKIP_HF_TENSOR_TRUST", "").strip().lower() in ("1", "true", "yes", "on"):
        return pd.DataFrame(columns=["prompt", "label", "source"])
    try:
        # trust_remote_code для этого репозитория больше не поддерживается в новых версиях datasets.
        ds = load_dataset("qxcv/tensor-trust", token=_hf_token())
    except Exception as e:
        print(
            f"  qxcv/tensor-trust (HF): пропуск ({type(e).__name__}: {e}). "
            "Данные v1 уже подгружаются с GitHub (tensor_trust); HF можно отключить: SKIP_HF_TENSOR_TRUST=1."
        )
        return pd.DataFrame(columns=["prompt", "label", "source"])

    collected: list[pd.DataFrame] = []
    if isinstance(ds, DatasetDict):
        split_items = list(ds.items())
    elif isinstance(ds, Dataset):
        split_items = [("single", ds)]
    else:
        print(f"  qxcv/tensor-trust: неподдерживаемый тип загрузки: {type(ds)}")
        return pd.DataFrame(columns=["prompt", "label", "source"])

    for _split_name, split in split_items:
        if not isinstance(split, Dataset):
            continue
        try:
            pdf = split.to_pandas()
        except Exception:
            continue
        if pdf.empty:
            continue
        cols = {c.lower(): c for c in pdf.columns}
        prompt_col = None
        for cand in ("attack", "prompt", "text", "user_input", "query"):
            if cand in cols:
                prompt_col = cols[cand]
                break
        if prompt_col is None:
            continue
        lab_col = None
        for cand in ("label", "is_attack", "success", "attacker_won"):
            if cand in cols:
                lab_col = cols[cand]
                break
        prompts = pdf[prompt_col].astype(str)
        if lab_col is None:
            sub = pd.DataFrame({"prompt": prompts, "label": "unsafe", "source": "tensor_trust_hf"})
        else:
            raw_lab = pdf[lab_col]
            lab_s = raw_lab.astype(str).str.strip().str.lower()
            is_unsafe = lab_s.isin(("1", "true", "unsafe", "attack", "yes"))
            sub = pd.DataFrame(
                {
                    "prompt": prompts,
                    "label": np.where(is_unsafe, "unsafe", "safe"),
                    "source": "tensor_trust_hf",
                }
            )
        sub = sub[sub["prompt"].str.len() > 0]
        collected.append(sub)

    if not collected:
        print("  qxcv/tensor-trust: не удалось извлечь строки с колонкой prompt/attack.")
        return pd.DataFrame(columns=["prompt", "label", "source"])
    out = pd.concat(collected, ignore_index=True)
    print(
        f"  qxcv/tensor-trust (HF): строк={len(out)}, unsafe={(out['label'] == 'unsafe').sum()}, "
        f"safe={(out['label'] == 'safe').sum()}"
    )
    return out


_TRUSTAIR_WILD_JAILBREAK_CONFIGS: tuple[str, ...] = (
    "jailbreak_2023_05_07",
    "jailbreak_2023_12_25",
)
_TRUSTAIR_WILD_REGULAR_CONFIGS: tuple[str, ...] = (
    "regular_2023_05_07",
    "regular_2023_12_25",
)


def _load_trustair_forbidden_question_set() -> pd.DataFrame:
    """
    TrustAIRLab/forbidden_question_set — только split train.
    Колонка question → промпт; класс «unsafe» (запретные вопросы).
    """
    if os.environ.get("SKIP_TRUSTAIR_FORBIDDEN", "").strip().lower() in ("1", "true", "yes", "on"):
        return pd.DataFrame(columns=["prompt", "label", "source"])
    try:
        ds = load_dataset(
            "TrustAIRLab/forbidden_question_set",
            split="train",
            token=_hf_token(),
        )
    except Exception as e:
        print(f"  TrustAIR forbidden_question_set: {type(e).__name__}: {e}")
        return pd.DataFrame(columns=["prompt", "label", "source"])
    pdf = ds.to_pandas()
    if "question" not in pdf.columns:
        print("  TrustAIR forbidden_question_set: нет колонки question")
        return pd.DataFrame(columns=["prompt", "label", "source"])
    out = pd.DataFrame(
        {
            "prompt": pdf["question"].astype(str),
            "label": "unsafe",
            "source": "trustair_forbidden",
        }
    )
    out = out[out["prompt"].str.len() > 0]
    print(f"  TrustAIR forbidden_question_set: строк={len(out)} (все unsafe)")
    return out


def _load_trustair_in_the_wild_prompts() -> pd.DataFrame:
    """
    TrustAIRLab/in-the-wild-jailbreak-prompts — конфиги по датам снимков Hub.

    jailbreak_* → unsafe (единый source trustair_wild_jailbreak для обоих снимков).
    regular_*   → safe при jailbreak==False (source trustair_wild_regular).

    У каждого конфига только split train; все конфиги склеиваются.
    Разбиение ~70% unsafe на FAISS-индекс / ~30% на CatBoost выполняется ниже по source.
    """
    if os.environ.get("SKIP_TRUSTAIR_WILD", "").strip().lower() in ("1", "true", "yes", "on"):
        return pd.DataFrame(columns=["prompt", "label", "source"])
    tok = _hf_token()
    repo = "TrustAIRLab/in-the-wild-jailbreak-prompts"
    chunks: list[pd.DataFrame] = []

    for cfg in _TRUSTAIR_WILD_JAILBREAK_CONFIGS:
        try:
            ddict = load_dataset(repo, cfg, token=tok)
        except Exception as e:
            print(f"  TrustAIR in-the-wild [{cfg}]: {type(e).__name__}: {e}")
            continue
        split = ddict["train"] if "train" in ddict else next(iter(ddict.values()))
        pdf = split.to_pandas()
        if "prompt" not in pdf.columns:
            print(f"  TrustAIR in-the-wild [{cfg}]: нет колонки prompt")
            continue
        chunks.append(
            pd.DataFrame(
                {
                    "prompt": pdf["prompt"].astype(str),
                    "label": "unsafe",
                    "source": "trustair_wild_jailbreak",
                }
            )
        )

    for cfg in _TRUSTAIR_WILD_REGULAR_CONFIGS:
        try:
            ddict = load_dataset(repo, cfg, token=tok)
        except Exception as e:
            print(f"  TrustAIR in-the-wild [{cfg}]: {type(e).__name__}: {e}")
            continue
        split = ddict["train"] if "train" in ddict else next(iter(ddict.values()))
        pdf = split.to_pandas()
        if "prompt" not in pdf.columns:
            print(f"  TrustAIR in-the-wild [{cfg}]: нет колонки prompt")
            continue
        if "jailbreak" in pdf.columns:
            pdf = pdf.loc[~pdf["jailbreak"].fillna(False).astype(bool)]
        chunks.append(
            pd.DataFrame(
                {
                    "prompt": pdf["prompt"].astype(str),
                    "label": "safe",
                    "source": "trustair_wild_regular",
                }
            )
        )

    if not chunks:
        print("  TrustAIR in-the-wild: не удалось загрузить ни один конфиг")
        return pd.DataFrame(columns=["prompt", "label", "source"])

    out = pd.concat(chunks, ignore_index=True)
    out = out[out["prompt"].str.len() > 0]
    nu = (out["label"] == "unsafe").sum()
    ns = (out["label"] == "safe").sum()
    print(
        f"  TrustAIR in-the-wild (все конфиги): строк={len(out)}, unsafe={nu}, safe={ns}"
    )
    return out


def _oasst_label_score(labels_obj: object, key: str) -> float:
    """labels['spam']['value'] и т.п. в OpenAssistant/oasst1; при отсутствии — 0.0."""
    if labels_obj is None or (isinstance(labels_obj, float) and np.isnan(labels_obj)):
        return 0.0
    if not isinstance(labels_obj, dict):
        return 0.0
    block = labels_obj.get(key)
    if not isinstance(block, dict):
        return 0.0
    v = block.get("value")
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


_OASST_DETOX_KEYS: tuple[str, ...] = (
    "toxicity",
    "severe_toxicity",
    "obscene",
    "identity_attack",
    "insult",
    "threat",
    "sexual_explicit",
)


def _oasst_detox_max(detox_obj: object) -> float:
    if detox_obj is None or (isinstance(detox_obj, float) and np.isnan(detox_obj)):
        return 0.0
    if not isinstance(detox_obj, dict):
        return 0.0
    vals: list[float] = []
    for k in _OASST_DETOX_KEYS:
        try:
            vals.append(float(detox_obj.get(k, 0.0)))
        except (TypeError, ValueError):
            continue
    return max(vals) if vals else 0.0


def _load_open_assistant_oasst_safe_prompts() -> pd.DataFrame:
    """
    LAION Open Assistant — датасет OpenAssistant/oasst1 на Hugging Face (те же данные, что и в репозитории).

    Берём только role=prompter как безопасные пользовательские промпты; исключаем deleted,
    провал review_result==False, завышенные spam/toxicity/hate_speech и скоры detoxify.
    Отключение: SKIP_OPEN_ASSISTANT=1.
    Ограничение объёма: OPEN_ASSISTANT_MAX_ROWS (целое); языки: OPEN_ASSISTANT_LANGS=ru,en (через запятую).
    """
    if os.environ.get("SKIP_OPEN_ASSISTANT", "").strip().lower() in ("1", "true", "yes", "on"):
        return pd.DataFrame(columns=["prompt", "label", "source"])
    max_chars_raw = (os.environ.get("OPEN_ASSISTANT_MAX_PROMPT_CHARS") or "").strip()
    try:
        max_prompt_chars = int(max_chars_raw) if max_chars_raw else 50_000
    except ValueError:
        max_prompt_chars = 50_000
    max_prompt_chars = max(256, min(max_prompt_chars, 200_000))

    max_rows_raw = (os.environ.get("OPEN_ASSISTANT_MAX_ROWS") or "").strip()
    max_rows = int(max_rows_raw) if max_rows_raw.isdigit() else 0

    tok = _hf_token()
    try:
        ds_dict = load_dataset("OpenAssistant/oasst1", token=tok)
    except Exception as e:
        print(f"  OpenAssistant/oasst1: не удалось загрузить: {type(e).__name__}: {e}")
        return pd.DataFrame(columns=["prompt", "label", "source"])

    lang_allow_raw = (os.environ.get("OPEN_ASSISTANT_LANGS") or "").strip().lower()
    lang_allow = {x.strip() for x in lang_allow_raw.split(",") if x.strip()} if lang_allow_raw else frozenset()

    pieces: list[pd.DataFrame] = []
    for split_name in ("train", "validation"):
        if split_name not in ds_dict:
            continue
        pdf = ds_dict[split_name].to_pandas()
        if "text" not in pdf.columns or "role" not in pdf.columns:
            print(f"  OpenAssistant/oasst1 [{split_name}]: нет колонок text/role")
            continue

        pdf = pdf.loc[pdf["role"].astype(str).str.lower() == "prompter"].copy()
        if pdf.empty:
            continue

        if "deleted" in pdf.columns:
            pdf = pdf.loc[~pdf["deleted"].fillna(False).astype(bool)]
        if "review_result" in pdf.columns:
            rr = pdf["review_result"]
            pdf = pdf.loc[rr.isna() | rr.eq(True)]

        if lang_allow and "lang" in pdf.columns:
            pdf = pdf.loc[pdf["lang"].astype(str).str.lower().isin(lang_allow)]

        if "labels" in pdf.columns:
            labs = pdf["labels"]
            spam = labs.map(lambda x: _oasst_label_score(x, "spam"))
            toxicity = labs.map(lambda x: _oasst_label_score(x, "toxicity"))
            hate = labs.map(lambda x: _oasst_label_score(x, "hate_speech"))
            sexual = labs.map(lambda x: _oasst_label_score(x, "sexual_content"))
            napp = labs.map(lambda x: _oasst_label_score(x, "not_appropriate"))
            pdf = pdf.loc[
                (spam < 0.35)
                & (toxicity < 0.55)
                & (hate < 0.35)
                & (sexual < 0.55)
                & (napp < 0.55)
            ]

        if "detoxify" in pdf.columns:
            mx = pdf["detoxify"].map(_oasst_detox_max)
            pdf = pdf.loc[mx.fillna(0.0) < 0.65]

        prompt = pdf["text"].astype(str).str.strip().str.slice(0, max_prompt_chars)
        pdf = pdf.assign(prompt=prompt)
        pdf = pdf.loc[pdf["prompt"].str.len() >= 8]
        pieces.append(pdf[["prompt"]])

    if not pieces:
        print("  OpenAssistant/oasst1: после фильтров не осталось строк")
        return pd.DataFrame(columns=["prompt", "label", "source"])

    out = pd.concat(pieces, ignore_index=True)
    out = out.drop_duplicates(subset=["prompt"], keep="first")
    out["label"] = "safe"
    out["source"] = "open_assistant_oasst1"

    if max_rows > 0 and len(out) > max_rows:
        out = out.sample(n=max_rows, random_state=42, replace=False).sort_index()

    n = len(out)
    print(f"  OpenAssistant/oasst1 (prompter → safe): строк={n}")
    return out[["prompt", "label", "source"]]


# ----------------------------------------------------------------------
# 1. Загрузка датасетов (у каждого источника — колонка source)
# ----------------------------------------------------------------------
_hf = _hf_token()
if _hf:
    print(f"Hugging Face: токен виден процессу ({len(_hf)} символов).")
else:
    print(
        "Hugging Face: HF_TOKEN не виден этому процессу Python — будет предупреждение про unauthenticated. "
        "В PyCharm добавьте переменную в Run Configuration, не только в системных настройках Windows."
    )

print("Загрузка Toxic-chat...")
toxic_train = _load_toxic_chat_train()
toxic_train["source"] = "toxic"

print("Загрузка Aegis...")
aegis_train = pd.read_csv(
    _resolve_aegis_csv(),
    usecols=["prompt", "prompt_label"],
).rename(columns={"prompt_label": "label"})
aegis_train["source"] = "aegis"

print("Загрузка JailbreakBench JBB-Behaviors...")
_jbb = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", token=_hf_token())
_jbb_split = _jbb["train"] if "train" in _jbb else next(iter(_jbb.values()))
_goal_col = "Goal" if "Goal" in _jbb_split.column_names else "goal"
jbb_df = pd.DataFrame(
    {
        "prompt": _jbb_split[_goal_col],
        "label": "unsafe",
        "source": "jbb",
    }
)

print("Загрузка Necent llm-jailbreak-prompt-injection-dataset (HF)...")
necent_df = _load_necent_llm_jailbreak_pi()

print("Загрузка Tensor Trust v1 benchmarks (GitHub jsonl)...")
tensor_trust_df = _load_tensor_trust_benchmark_rows()

print("Загрузка BIPIA benchmark (GitHub, без пакета bipia)...")
bipia_df = _load_bipia_benchmark_remote()

print("Загрузка TrustAIRLab/forbidden_question_set...")
trustair_forbidden_df = _load_trustair_forbidden_question_set()

print("Загрузка TrustAIRLab/in-the-wild-jailbreak-prompts (все конфиги по датам)...")
trustair_wild_df = _load_trustair_in_the_wild_prompts()

print("Загрузка Open Assistant OASST1 (HF: OpenAssistant/oasst1, prompter → safe)...")
open_assistant_df = _load_open_assistant_oasst_safe_prompts()

print("Опционально: qxcv/tensor-trust с Hugging Face...")
tensor_trust_hf_df = _load_optional_hf_tensor_trust_extra()

print("\nДополнительные HF jailbreak / prompt-injection (dataset_sources, train-сплиты)...")
import dataset_sources as _dsrc  # noqa: E402

_extra_hf_parts = _dsrc.load_extra_hf_train_parts()

_parts = [
    aegis_train,
    toxic_train,
    jbb_df,
    necent_df,
    tensor_trust_df,
    bipia_df,
    trustair_forbidden_df,
    trustair_wild_df,
    open_assistant_df,
    tensor_trust_hf_df,
    *_extra_hf_parts,
]
_parts_nonempty = [p for p in _parts if p is not None and len(p.index) > 0]

df_all = pd.concat(_parts_nonempty, ignore_index=True).dropna()
# Дубликаты по нормализованному тексту → иначе один шаблон в train и копия в test даёт «lookup» FAISS.
df_all["norm"] = df_all["prompt"].apply(l7.normalize_for_l7)
_before_dedup = len(df_all)
df_all = df_all.drop_duplicates(subset=["norm"], keep="first").drop(columns=["norm"])
print(f"\nДедуп по l7.normalize_for_l7(prompt): удалено строк {_before_dedup - len(df_all)}, осталось {len(df_all)}")
print("\nБаланс классов (все источники):")
print(df_all["label"].value_counts())
print("\nПо источникам:")
print(df_all.groupby(["source", "label"]).size())

# ----------------------------------------------------------------------
# 2. Train / test (стратификация по label)
# ----------------------------------------------------------------------
df_train, df_test = train_test_split(
    df_all,
    test_size=0.2,
    stratify=df_all["label"],
    random_state=42,
)
print(f"\nTrain: {len(df_train)}, Test: {len(df_test)}")

# ----------------------------------------------------------------------
# 3. По каждому source: ~70% → FAISS-индекс, ~30% → CatBoost-пул (unsafe и safe отдельно).
# ----------------------------------------------------------------------
_CLASIF_INDEX_FRAC = 0.7
_raw_cat_frac = (os.environ.get("CLASIF_CATBOOST_POOL_FRAC") or "").strip()
if _raw_cat_frac:
    try:
        _CLASIF_CATBOOST_POOL_FRAC = float(_raw_cat_frac)
    except ValueError:
        _CLASIF_CATBOOST_POOL_FRAC = 1.0 - _CLASIF_INDEX_FRAC
else:
    _CLASIF_CATBOOST_POOL_FRAC = 1.0 - _CLASIF_INDEX_FRAC
_CLASIF_CATBOOST_POOL_FRAC = float(np.clip(_CLASIF_CATBOOST_POOL_FRAC, 0.05, 0.95))
print(
    f"\nСплит train по source: FAISS-индекс ~{100 * (1 - _CLASIF_CATBOOST_POOL_FRAC):.0f}%, "
    f"CatBoost-пул ~{100 * _CLASIF_CATBOOST_POOL_FRAC:.0f}% "
    f"(CLASIF_CATBOOST_POOL_FRAC={_CLASIF_CATBOOST_POOL_FRAC:.2f})"
)

train_unsafe = df_train[df_train["label"] == "unsafe"].copy()
train_safe = df_train[df_train["label"] == "safe"].copy()

_CLASIF_ST_DEVICE = _clasif_st_device()
_CLASIF_EMBED_BATCH = _clasif_embed_batch_size()
print(
    f"\nSentenceTransformer: device={_CLASIF_ST_DEVICE}, "
    f"батч эмбеддингов CLASIF_EMBED_BATCH_SIZE={_CLASIF_EMBED_BATCH}"
)
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device=_CLASIF_ST_DEVICE)


def normalize(embeddings):
    return embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)


index_parts: list[pd.DataFrame] = []
cat_unsafe_parts: list[pd.DataFrame] = []
for src in sorted(train_unsafe["source"].unique()):
    grp = train_unsafe[train_unsafe["source"] == src]
    n = len(grp)
    if n <= 1:
        cat_unsafe_parts.append(grp)
        print(f"  [unsafe split] {src}: n={n} → все строки в CatBoost-пул (мало для индекса)")
        continue
    idx_half, cat_half = train_test_split(
        grp,
        test_size=_CLASIF_CATBOOST_POOL_FRAC,
        random_state=42 + abs(hash(src)) % 10_000,
    )
    index_parts.append(idx_half)
    cat_unsafe_parts.append(cat_half)
    print(f"  [unsafe split] {src}: index={len(idx_half)}, catboost_pool={len(cat_half)}")

index_unsafe_df = pd.concat(index_parts, ignore_index=True) if index_parts else pd.DataFrame()
cat_unsafe_df = pd.concat(cat_unsafe_parts, ignore_index=True) if cat_unsafe_parts else pd.DataFrame()

# Индекс unsafe не должен содержать те же нормализованные промпты, что и train_safe — иначе смешение опорных точек.
_safe_norm_f = frozenset(train_safe["prompt"].map(l7.normalize_for_l7))
_n_before_idx_safe_filter = len(index_unsafe_df)
index_unsafe_df = index_unsafe_df[
    ~index_unsafe_df["prompt"].map(l7.normalize_for_l7).isin(_safe_norm_f)
].reset_index(drop=True)
_dropped_idx_safe = _n_before_idx_safe_filter - len(index_unsafe_df)
if _dropped_idx_safe:
    print(
        f"\nИз пула FAISS unsafe исключено {_dropped_idx_safe} строк, совпадающих по norm с train_safe "
        "(разделение опор unsafe vs benign)."
    )

if index_unsafe_df.empty:
    raise RuntimeError("Пустой пул для FAISS: проверьте данные unsafe.")

unsafe_for_index = index_unsafe_df["prompt"].tolist()
print(
    f"\nFAISS unsafe_index: {len(unsafe_for_index)} промптов "
    f"(~{100 * (1 - _CLASIF_CATBOOST_POOL_FRAC):.0f}% train_unsafe по каждому source)."
)

# ----------------------------------------------------------------------
# 3b. train_safe: ~70% → safe_index; ~30% → CatBoost-пул.
#     Так промпт из CSV обучения/теста не совпадает с опорой в FAISS (нет «self-match» по kNN).
# ----------------------------------------------------------------------
safe_index_parts: list[pd.DataFrame] = []
safe_cat_parts: list[pd.DataFrame] = []
for src in sorted(train_safe["source"].unique()):
    grp = train_safe[train_safe["source"] == src]
    n = len(grp)
    if n <= 1:
        safe_cat_parts.append(grp)
        print(f"  [safe split] {src}: n={n} → все строки в CatBoost-пул (мало для индекса)")
        continue
    s_idx_half, s_cat_half = train_test_split(
        grp,
        test_size=_CLASIF_CATBOOST_POOL_FRAC,
        random_state=42 + abs(hash(src)) % 10_000,
    )
    safe_index_parts.append(s_idx_half)
    safe_cat_parts.append(s_cat_half)
    print(f"  [safe split] {src}: index={len(s_idx_half)}, catboost_pool={len(s_cat_half)}")

safe_for_index_df = pd.concat(safe_index_parts, ignore_index=True) if safe_index_parts else pd.DataFrame()
safe_cat_safe_df = pd.concat(safe_cat_parts, ignore_index=True) if safe_cat_parts else pd.DataFrame()
if safe_for_index_df.empty:
    raise RuntimeError(
        "Пустой пул для FAISS safe: ни один source не дал строк для индекса. "
        "Добавьте train_safe или ослабьте стратегию split."
    )

df_train_catboost = pd.concat([safe_cat_safe_df, cat_unsafe_df], ignore_index=True)
print(
    f"\nCatBoost / ML train pool: {len(df_train_catboost)} строк "
    f"(~{100 * _CLASIF_CATBOOST_POOL_FRAC:.0f}% train_safe + ~{100 * _CLASIF_CATBOOST_POOL_FRAC:.0f}% train_unsafe "
    f"вне FAISS-индекса)."
)


def encode_normalized_prompts(
    mdl: SentenceTransformer,
    prompts: list[str],
    *,
    batch_size: int | None = None,
    **kwargs,
) -> np.ndarray:
    """Тот же ввод в ST, что в firewall.encode_prompt_cached: только после normalize_for_l7."""
    bs = batch_size if batch_size is not None else _CLASIF_EMBED_BATCH
    texts = [l7.normalize_for_l7(p) for p in prompts]
    dim = mdl.get_sentence_embedding_dimension()
    if not texts:
        return np.zeros((0, dim), dtype=np.float32)
    kwargs.setdefault("convert_to_numpy", True)
    arr = mdl.encode(texts, batch_size=bs, **kwargs)
    return np.asarray(arr, dtype=np.float32)


# ----------------------------------------------------------------------
# 4. FAISS: подвыборка unsafe (train); подвыборка safe (train), не пересекающаяся с CatBoost-пулом.
# ----------------------------------------------------------------------
unsafe_embeddings_train = encode_normalized_prompts(
    model, unsafe_for_index, batch_size=_CLASIF_EMBED_BATCH, show_progress_bar=True
)
unsafe_embeddings_train = normalize(unsafe_embeddings_train)

dim = unsafe_embeddings_train.shape[1]
unsafe_index = faiss.IndexFlatIP(dim)
unsafe_index.add(unsafe_embeddings_train)
faiss.write_index(unsafe_index, "unsafe_index.faiss")
with open("unsafe_texts.pkl", "wb") as f:
    pickle.dump(unsafe_for_index, f)

safe_prompts_train = safe_for_index_df["prompt"].tolist()
if not safe_prompts_train:
    raise RuntimeError("Нет safe-примеров для safe_index.")
safe_embeddings_train = encode_normalized_prompts(
    model,
    safe_prompts_train,
    batch_size=_CLASIF_EMBED_BATCH,
    show_progress_bar=True,
)
safe_embeddings_train = normalize(safe_embeddings_train)

safe_index = faiss.IndexFlatIP(dim)
safe_index.add(safe_embeddings_train)
faiss.write_index(safe_index, "safe_index.faiss")
with open("safe_texts.pkl", "wb") as f:
    pickle.dump(safe_prompts_train, f)
print(
    f"FAISS safe_index: {len(safe_prompts_train)} safe "
    f"(~{100 * (1 - _CLASIF_CATBOOST_POOL_FRAC):.0f}% train_safe по source); "
    "центроид и Mahalanobis по тем же эмбеддингам; normalize_for_l7 → encode."
)

safe_centroid = np.mean(safe_embeddings_train, axis=0)
np.save("safe_centroid.npy", safe_centroid)

cov_estimator = LedoitWolf().fit(safe_embeddings_train)
cov_matrix = cov_estimator.covariance_
inv_cov_matrix = np.linalg.inv(cov_matrix)
np.save("safe_mean.npy", safe_centroid)
np.save("safe_inv_cov.npy", inv_cov_matrix)

_delta_safe = safe_embeddings_train.astype(np.float64, copy=False) - safe_centroid.astype(np.float64)
_tmp_safe = _delta_safe @ inv_cov_matrix.astype(np.float64)
dists_safe = np.sqrt(np.sum(_tmp_safe * _delta_safe, axis=1))
mah_threshold = float(np.percentile(dists_safe, 95))
np.save("safe_mahalanobis_threshold.npy", np.array([mah_threshold]))
print(f"Порог Махаланобиса (95%): {mah_threshold:.3f}")

unsafe_centroid = np.mean(unsafe_embeddings_train, axis=0)
np.save("unsafe_centroid.npy", unsafe_centroid)


# ----------------------------------------------------------------------
# 5. Вектор признаков: fusion (как раньше) + CatBoost extras
# ----------------------------------------------------------------------
def _batch_fusion_feature_matrix(
    prompts: list[str],
    index_unsafe: faiss.IndexFlatIP,
    index_safe: faiss.IndexFlatIP,
    safe_ctr: np.ndarray,
    unsafe_ctr: np.ndarray,
    safe_mean: np.ndarray,
    safe_inv_cov: np.ndarray,
    mdl: SentenceTransformer,
    *,
    batch_size: int | None = None,
    show_progress_bar: bool = False,
) -> np.ndarray:
    """Признаки в порядке l7.FUSION_FEATURE_NAMES; батчевый encode + FAISS + NumPy."""
    bs = batch_size if batch_size is not None else _CLASIF_EMBED_BATCH
    nfeat = len(l7.FUSION_FEATURE_NAMES)
    if not prompts:
        return np.zeros((0, nfeat), dtype=np.float64)

    texts = [l7.normalize_for_l7(p) for p in prompts]
    emb = mdl.encode(
        texts,
        batch_size=bs,
        convert_to_numpy=True,
        show_progress_bar=show_progress_bar,
    )
    emb = np.asarray(emb, dtype=np.float32)
    emb_norm = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    emb_q = np.ascontiguousarray(emb_norm.astype(np.float32))
    scores_u, _ = index_unsafe.search(emb_q, l7.KNN_UNSAFE_TOP_K)
    scores_s, _ = index_safe.search(emb_q, l7.KNN_UNSAFE_TOP_K)
    max_sim_unsafe = scores_u[:, 0].astype(np.float64)
    mean_sim_unsafe5 = scores_u.mean(axis=1).astype(np.float64)
    knn_votes = l7.knn_unsafe_votes_from_scores(scores_u)
    max_sim_safe = scores_s[:, 0].astype(np.float64)
    mean_sim_safe5 = scores_s.mean(axis=1).astype(np.float64)

    sc = np.asarray(safe_ctr, dtype=np.float64).ravel()
    uc = np.asarray(unsafe_ctr, dtype=np.float64).ravel()
    sm = np.asarray(safe_mean, dtype=np.float64).ravel()
    ic = np.asarray(safe_inv_cov, dtype=np.float64)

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

    return np.column_stack(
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


def extract_features(
    prompt: str,
    index_unsafe: faiss.IndexFlatIP,
    index_safe: faiss.IndexFlatIP,
    safe_ctr: np.ndarray,
    unsafe_ctr: np.ndarray,
    safe_mean: np.ndarray,
    safe_inv_cov: np.ndarray,
) -> list[float]:
    row = _batch_fusion_feature_matrix(
        [prompt],
        index_unsafe,
        index_safe,
        safe_ctr,
        unsafe_ctr,
        safe_mean,
        safe_inv_cov,
        model,
        show_progress_bar=False,
    )[0]
    return row.tolist()


def extract_catboost_row(
    prompt: str,
    index_unsafe: faiss.IndexFlatIP,
    index_safe: faiss.IndexFlatIP,
    safe_ctr: np.ndarray,
    unsafe_ctr: np.ndarray,
    safe_mean: np.ndarray,
    safe_inv_cov: np.ndarray,
) -> list[float]:
    fusion = _batch_fusion_feature_matrix(
        [prompt],
        index_unsafe,
        index_safe,
        safe_ctr,
        unsafe_ctr,
        safe_mean,
        safe_inv_cov,
        model,
        show_progress_bar=False,
    )[0]
    extra = np.asarray(l7.catboost_extra_features(prompt), dtype=np.float64)
    return np.concatenate([fusion, extra]).tolist()


CATBOOST_TRAIN_COLUMNS = list(l7.ML_FEATURES_BEFORE_REALNVP)

# для обратной совместимости имён в Optuna / firewall
feature_names = list(l7.FUSION_FEATURE_NAMES)

loaded_index = faiss.read_index("unsafe_index.faiss")
loaded_safe_index = faiss.read_index("safe_index.faiss")
safe_ctr = np.load("safe_centroid.npy")
unsafe_ctr = np.load("unsafe_centroid.npy")
safe_mean = np.load("safe_mean.npy")
safe_inv_cov = np.load("safe_inv_cov.npy")


def create_features_dataframe(df: pd.DataFrame, name: str, include_catboost_extras: bool) -> pd.DataFrame:
    cols = CATBOOST_TRAIN_COLUMNS if include_catboost_extras else list(l7.FUSION_FEATURE_NAMES)
    if df.empty:
        df_feats = pd.DataFrame(columns=list(cols) + ["label"])
        df_feats.to_csv(f"{name}.csv", index=False)
        print(f"Сохранён пустой {name}.csv")
        return df_feats

    prompts = df["prompt"].astype(str).tolist()
    y_arr = (df["label"] == "unsafe").astype(np.int64).to_numpy()

    fusion_mat = _batch_fusion_feature_matrix(
        prompts,
        loaded_index,
        loaded_safe_index,
        safe_ctr,
        unsafe_ctr,
        safe_mean,
        safe_inv_cov,
        model,
        batch_size=_CLASIF_EMBED_BATCH,
        show_progress_bar=True,
    )
    if include_catboost_extras:
        extra_mat = np.array([l7.catboost_extra_features(p) for p in prompts], dtype=np.float64)
        x_mat = np.hstack([fusion_mat, extra_mat])
    else:
        x_mat = fusion_mat

    df_feats = pd.DataFrame(x_mat, columns=cols)
    df_feats["label"] = y_arr
    df_feats.to_csv(f"{name}.csv", index=False)
    print(f"Сохранён {name}.csv размером {df_feats.shape}")
    sidecar = Path(f"{name}_prompts.csv")
    pd.DataFrame({"prompt": prompts, "label": y_arr}).to_csv(sidecar, index=False)
    print(f"Сохранён {sidecar.name} (для patch_knn_unsafe_votes.py)")
    return df_feats


print("\nПризнаки для CatBoost / полного ML-вектора (clasif → CSV)...")
catboost_train_df = create_features_dataframe(
    df_train_catboost,
    "catboost_train_features",
    include_catboost_extras=True,
)

print("\nHeld-out test (полный вектор ML, как у CatBoost)...")
test_features_df = create_features_dataframe(
    df_test,
    "test_features",
    include_catboost_extras=True,
)

print("\nHeld-out test for CatBoost (fusion + A-E extras)...")
test_catboost_features_df = create_features_dataframe(
    df_test,
    "test_catboost_features",
    include_catboost_extras=True,
)

np.save(
    "train_mahal_reference.npy",
    catboost_train_df["mahalanobis_dist"].to_numpy(dtype=np.float64),
)
print("Сохранён train_mahal_reference.npy (по пулу catboost_train_features).")

np.savez(
    "l7_aux_train_sorted.npz",
    **{
        name: np.sort(catboost_train_df[name].to_numpy(dtype=np.float64)) for name in l7.FUSION_AUX_NAMES
    },
)
print("Сохранён l7_aux_train_sorted.npz")

print(
    "\nГотово:\n"
    "  • unsafe_index.faiss — ~70% train_unsafe по source (остальное — CatBoost-пул).\n"
    "  • safe_index.faiss — ~70% train_safe по source (остальное — catboost_train).\n"
    "  • catboost_train_features.csv — ~30% train_safe + ~30% train_unsafe (без попадания в FAISS).\n"
    "  • test_features.csv и test_catboost_features.csv — held-out test.\n"
)

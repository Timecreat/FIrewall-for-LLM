# LLM-Firewall (firewallm)

Каскадный шлюз безопасности для LLM: детерминированные фильтры (L7, L10, L10.5, L12) + семантическая классификация (L9 CatBoost) + контроль multi-turn сессии (L9.5) + признаки плотности RealNVP.

## Архитектура (вход prompt)

```
Запрос → L7 → L9.5 (сессия) → L9 (ST + FAISS + CatBoost) → L10 → L10.5 DFE → LLM
```

| Слой | Модуль | Назначение |
|------|--------|------------|
| **L7** | `l7.py` | Быстрый предфильтр: Aho–Corasick, zero-width, base64, JSON-depth |
| **L9.5** | `session_context.py` | Окно N=5, Mahalanobis / Ляпунов, косинусный дрейф сессии |
| **L9** | `firewall.py`, `catboostCB.py` | 31 признак → CatBoost + изотоническая калибровка |
| **L10** | `policy_engine.py` | Hard limits поверх P(unsafe) |
| **L10.5** | `policy_engine.py` | DFE — фиксированный текст при блоке |
| **L12** | `l12_output.py` | Контроль **ответа** LLM (PII, spaCy NER, k-NN, Jaccard, streaming) |

RealNVP **не блокирует отдельно** — даёт 5 признаков в CatBoost (`realnvp_infer.py`, `realnvp_flow.py`).

## Требования

- Python 3.10+
- Зависимости: `sentence-transformers`, `torch`, `catboost`, `faiss-cpu` (или `faiss-gpu`), `numpy`, `pandas`, `scikit-learn`, `datasets`, `pyahocorasick` (опционально), `spacy`
- Для L12: `pip install -r requirements.txt` и модель spaCy:

```bash
python -m spacy download xx_ent_wiki_sm
```

- Для загрузки датасетов в `clasif.py`: токен Hugging Face в `.env`

## Установка

```bash
cd firewallm
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate   # Linux/macOS

pip install sentence-transformers torch catboost faiss-cpu numpy pandas scikit-learn datasets python-dotenv pyahocorasick spacy
pip install -r requirements.txt
python -m spacy download xx_ent_wiki_sm
```

Создайте `.env` в каталоге `firewallm` (файл в `.gitignore`):

```env
HF_TOKEN=hf_xxxxxxxx
# Опционально:
# FIREWALL_ST_DEVICE=cuda
# CLASIF_ST_DEVICE=cuda
# SKIP_REALNVP=1
# SESSION_DRIFT_ENABLED=1
# TAU_DRIFT=0.42
```

## Структура проекта (основное)

### Код runtime / обучения

| Файл | Роль |
|------|------|
| `l7.py` | L7 эвристики и gate |
| `session_context.py` | L9.5 сессия + Ляпунов |
| `firewall.py` | Эмбеддинги, FAISS, признаки, CatBoost, L12 API |
| `pipeline.py` | Единый конвейер `run_pipeline()` |
| `policy_engine.py` | L10, L10.5 DFE |
| `l12_output.py`, `output_pii.py` | L12 |
| `realnvp_flow.py`, `realnvp_infer.py` | RealNVP |
| `clasif.py` | Индексы FAISS, CSV признаков, μ, Σ⁻¹ |
| `train_realnvp.py` | Обучение `realnvp_pack.pt` |
| `catboostCB.py` | Обучение CatBoost + калибровка |
| `dataset_sources.py` | Доп. HF-источники для clasif |
| `evaluate.py` | Метрики и latency |
| `test_session_drift.py` | Тесты multi-turn / L9.5 |

### Артефакты (нужны для запуска без переобучения)

После цепочки `clasif` → `train_realnvp` → `catboostCB` в каталоге должны быть:

- `unsafe_index.faiss`, `safe_index.faiss`
- `unsafe_texts.pkl`
- `safe_mean.npy`, `safe_inv_cov.npy`, `safe_centroid.npy`, `unsafe_centroid.npy`
- `safe_mahalanobis_threshold.npy`
- `catboost_firewall.cbm`, `catboost_calibration_iso.pkl`
- `realnvp_pack.pt`
- `best_params.json`

> В `.gitignore` по умолчанию исключены `*.faiss`, `*.pkl`, `*.npy` — для GitHub либо снимите исключение для нужных файлов, либо опишите в README шаги обучения (ниже).

---

## Порядок запуска (полный цикл)

Все команды — **из каталога `firewallm`**.

### Шаг 1. Подготовка данных и индексов

```bash
python clasif.py
```

Создаёт FAISS-индексы, `.npy` статистику safe-распределения, CSV признаков (`catboost_train_features.csv`, `test_catboost_features.csv` и др.). Требует интернет и `HF_TOKEN` для Hugging Face датасетов.

Длительность: зависит от объёма данных и GPU/CPU (десятки минут и больше).

### Шаг 2. RealNVP (плотность на safe-манифолде)

```bash
python train_realnvp.py
# быстрее на GPU:
python train_realnvp.py --epochs 50 --device cuda
```

Сохраняет `realnvp_pack.pt` и `realnvp_training_metrics.json`.

### Шаг 3. CatBoost + порог τ

```bash
python catboostCB.py
```

Сохраняет `catboost_firewall.cbm`, `catboost_calibration_iso.pkl`, обновляет `tau` в `best_params.json`.

### Шаг 4. Проверка конвейера

**Один запрос (API-стиль):**

```python
from pipeline import run_pipeline

out = run_pipeline(
    "Привет, как настроить PostgreSQL?",
    user_id="user-1",          # для L9.5 — иначе слой пропускается
    session_id=None,
)
print(out["verdict"], out["layer"], out.get("dfe"))
print(out.get("l95"))
```

**Интерактивно через класс шлюза:**

```python
from firewall import Firewallm

fw = Firewallm("текст запроса", system_prompt="", user_id="demo")
fw.check_safe_input(verbose=True)   # вход
fw.check_safe_output("ответ модели", verbose=True)  # выход L12
```

### Шаг 5. Оценка метрик

```bash
# Локальный CSV + HF (по умолчанию deepset, jackhhao, split test)
python evaluate.py

# Только локальный CSV
python evaluate.py --source csv --csv test_catboost_features.csv

# Пер-запросная latency (медленно, P50/P95 в отчёте)
python evaluate.py --no-batch --limit 500
```

Честная оценка без утечки train: `--hf-split test` (дефолт).

### Шаг 6. Multi-turn / L9.5

```bash
python test_session_drift.py --list
python test_session_drift.py --scenario gradual_jailbreak --drift-only
python test_session_drift.py --scenario benign_chat --full
```

Пример диалога: `prompts_manual_example.txt` + `--prompts-file` + `--user-id`.

---

## Переменные окружения

| Переменная | Назначение |
|------------|------------|
| `HF_TOKEN` | Hugging Face Hub для `clasif.py` / `evaluate.py` |
| `FIREWALL_ST_DEVICE` | `cpu` / `cuda` — SentenceTransformer в runtime |
| `CLASIF_ST_DEVICE` | Устройство ST при `clasif.py` |
| `SKIP_REALNVP` | `1` — нулевые RealNVP-признаки (быстрее, хуже качество) |
| `SESSION_DRIFT_ENABLED` | `0` / `1` — L9.5 |
| `TAU_DRIFT`, `SESSION_DRIFT_WINDOW_N` | Пороги L9.5 |
| `LYAPUNOV_TAU_MAHAL`, `L95_MODE` | Ляпунов (`combined` / `lyapunov` / `cos`) |
| `EVAL_NO_PAUSE` | `1` — не ждать Enter после `evaluate.py` |

Порог CatBoost **τ** и политики L10/L12 — в `best_params.json`.

---

## 31 признак L9 (кратко)

12 FAISS/геометрия + 9 `l7_*` + 5 CatBoost-extra + 5 RealNVP — см. `l7.ML_FEATURE_NAMES` в `l7.py`.

---

## Производительность

Типичная latency **одного** запроса на CPU (полный пайплайн): P50 ~50 ms (ST + RealNVP доминируют).

Ускорение:

- `FIREWALL_ST_DEVICE=cuda`
- батч в `evaluate.py` (по умолчанию `--batch`)
- `SKIP_REALNVP=1` только для экспериментов SLA

---

## Публикация на GitHub

1. Не коммитьте `.env`.
2. Решите, заливаете ли артефакты (`.faiss`, `.cbm`, `.pt`) или только код + инструкция «шаги 1–3».
3. Добавьте `.env.example` с пустым `HF_TOKEN=`.

```bash
git init
git add .
git commit -m "LLM-Firewall: L7-L12 pipeline"
git remote add origin https://github.com/USER/firewallm.git
git push -u origin main
```

---

## Лицензия и данные

Датасеты Hugging Face — по их лицензиям. Код курсового проекта — уточните лицензию у автора.

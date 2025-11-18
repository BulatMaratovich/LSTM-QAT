# LSTM-QAT: квантизованные модели анализа тональности IMDB

Этот проект обучает и оценивает LSTM‑классификатор тональности на датасете IMDB и сравнивает несколько стратегий квантизации до INT8 (LSQ, PACT, APoT, QDrop, AdaRound PTQ). Репозиторий включает:

- единый код обучения/оценки для FP32 и «квантизованных» вариантов,
- поиск архитектуры (NAS) для FP32‑«учителя» на базе Optuna,
- бенчмаркинг инференса на CPU с измерением латентности и пропускной способности,
- утилиты сравнения (`scripts/compare_cpu_metrics.py`, `scripts/export_results.py`) для построения таблиц и графиков.

Цель — PyTorch 2.1+, запуск на CPU или CUDA, при желании — логирование в ClearML.

---

## Быстрый старт

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# базовый FP32 (маленькая, 1‑слойная модель)
python -m quant_experiments.train --config configs/lstm_small.yaml

# лучшая FP32‑архитектура, найденная Optuna
python -m quant_experiments.train --config results/optuna/lstm_nas_best_config_20251104_002115.yaml

# quantization‑aware training (QAT)
python -m quant_experiments.train --config configs/quant_lsq.yaml
python -m quant_experiments.train --config configs/quant_pact.yaml
python -m quant_experiments.train --config configs/quant_apot.yaml
python -m quant_experiments.train --config configs/quant_qdrop.yaml

# post‑training квантизация (AdaRound PTQ)
python -m quant_experiments.train --config configs/quant_adaround.yaml
```

Вспомогательные скрипты:

```bash
# запустить baseline + все квант‑конфиги (сначала поправьте пути к данным)
./scripts/run_all.sh

# поиск архитектуры LSTM и гиперпараметров оптимизатора
python scripts/optuna_lstm_nas.py --trials 360 --epochs 8 --base-config configs/base.yaml

# собрать results/*.json в CSV/PNG‑графики
python scripts/export_results.py

# агрегировать CPU‑бенчмарки в CSV + Markdown‑таблицу
python scripts/compare_cpu_metrics.py
```

---

## Структура репозитория

```text
.
├── configs/                     # Базовые и квант‑конфиги (с base_config‑цепочками)
├── docker/                      # Dockerfile для воспроизводимых запусков
├── quant_experiments/           # Модули обучения, оценки и квантизации
│   ├── data.py                  # Загрузка IMDB (HF или локальный CSV), токенизация
│   ├── models.py                # SentimentLSTM (обычный и «gate‑level» варианты)
│   ├── train.py / evaluate.py   # Основные CLI‑точки
│   ├── quant/                   # Стратегии LSQ, PACT, APoT, QDrop, AdaRound
│   └── utils.py                 # Загрузка конфигов, логирование, фиксация сидов и т.п.
├── results/                     # JSON‑метрики, артефакты Optuna, сводные таблицы
├── runs/                        # Чекпоинты моделей + токенизаторы
├── scripts/                     # NAS, экспорт, бенчмаркинг
└── README.md
```

---

## Датасет и токенизатор

- Источник по умолчанию: датасет HuggingFace `imdb` (в `configs/base.yaml` стоит `paths.dataset_source: huggingface`). Первый запуск скачивает данные в `.cache/hf_datasets/`, дальше используется кэш.
- Локальные данные: установите `paths.dataset_source: local` и укажите `paths.dataset_path` / `paths.format` (ожидаются колонки `text` и `label`).
- Токенизатор: простой whitespace/regex‑токенизатор с ограничениями `vocab_size=20_000`, `max_length=200` (или 400 в лучшем Optuna‑конфиге), `min_freq=2`, приведение к нижнему регистру. Сохраняется в `runs/<run_name>/tokenizer.npz` и автоматически подгружается при оценке.

---

## Обучение и оценка

### Обучение

- `quant_experiments.train` принимает любой YAML‑конфиг; можно указать `base_config` (см. `configs/base.yaml`), чтобы переопределять только нужные поля.
- Для воспроизводимости используются `experiment.seed` (по умолчанию 42) и детерминированные настройки cuDNN.
- Чекпоинты и снимки токенизатора лежат в `runs/<run_name>/`.
- История метрик и итоговые результаты сохраняются в `results/<run_name>.json`.

### Оценка и бенчмарк на CPU (PyTorch)

Оценка чекпоинта на тестовой выборке с подсчётом метрик + подготовка JSON для CPU‑бенчмарка:

```bash
python -m quant_experiments.evaluate \
  --config configs/quant_lsq.yaml \
  --checkpoint runs/lsq_qat/best.ckpt \
  --split test

# бенчмарк на CPU (сохраняет JSON в results/*cpu_eval.json)
python scripts/compare_cpu_metrics.py \
  --inputs "results/*cpu_eval.json" \
  --baseline optuna_best_fp32
```

CLI `evaluate` считает accuracy / F1 / ROC‑AUC / confusion matrix для любого сплита. CPU‑бенчмарки (`results/*cpu_eval.json`) дополнительно содержат:

- общее число примеров и затраченное время,
- пропускную способность (samples/s),
- среднюю и медианную латентность на пример.

### Экспорт в ONNX и бенчмарк ONNXRuntime

Экспорт обученных чекпоинтов в ONNX и бенчмарк через ONNXRuntime на CPU:

```bash
# экспорт всех моделей, для которых есть *cpu_eval.json (в onnx_exports/)
python scripts/export_all_to_onnx.py

# бенчмарк ONNXRuntime на CPU (запишет results/*_onnx_cpu_eval.json)
python scripts/onnx_cpu_eval.py \
  --inputs "results/*cpu_eval.json" \
  --split test \
  --onnx-dir onnx_exports
```

Зависимости ONNX‑стека (нужно поставить один раз):

```bash
pip install onnx onnxscript onnxruntime
```

Сводку по ONNX‑бенчмарку можно собрать тем же скриптом, что и для PyTorch:

```bash
python scripts/compare_cpu_metrics.py \
  --inputs "results/*onnx_cpu_eval.json" \
  --baseline optuna_best_fp32
```

---

## Таблица 1. Результаты бенчмарка на CPU (PyTorch, тест IMDB)

Измерения сделаны на кэшированном HF‑датасете с `num_workers=0` (чтобы избежать ограничений окружения). Пропускная способность — в запросах/сек, латентность — средняя по одному примеру.

| Модель                | Метод    | Accuracy | F1     | ROC-AUC | Loss   | Throughput (req/s) | Avg latency (ms) |
|-----------------------|----------|---------:|-------:|--------:|-------:|-------------------:|-----------------:|
| `optuna_best_fp32`    | –        | 0.8698   | 0.8664 | 0.9425  | 0.3888 | 188.28             | 5.17             |
| `baseline_fp32` (1‑слойная) | –  | 0.8398   | 0.8390 | 0.9092  | 0.5654 | 624.79             | 1.48             |
| `lsq_qat`             | LSQ      | 0.8400   | 0.8429 | 0.8628  | 0.5620 | 604.26             | 1.53             |
| `pact_qat`            | PACT     | 0.8465   | 0.8453 | 0.9168  | 0.6874 | 541.05             | 1.74             |
| `apot_qat`            | APoT     | 0.8450   | 0.8457 | 0.9187  | 0.4625 | 642.07             | 1.45             |
| `qdrop_qat`           | QDrop    | 0.8431   | 0.8426 | 0.9143  | 0.6786 | 619.34             | 1.51             |
| `adaround_ptq`        | AdaRound | 0.8397   | 0.8389 | 0.9092  | 0.5654 | 636.18             | 1.46             |

Источник: `results/*cpu_eval.json`, агрегировано скриптом `scripts/compare_cpu_metrics.py` (он же пишет `results/cpu_metrics_summary.csv` и `.md`).

Краткие выводы:

- Лучший FP32‑учитель (3‑слойный LSTM от Optuna) даёт максимальные accuracy/F1, но ~в 3 раза медленнее на CPU по сравнению с лёгкими вариантами; его удобно использовать как эталон.
- APoT и AdaRound показывают лучший компромисс точность/скорость (≤1.5 мс на пример при accuracy ~0.845).
- Все INT8‑варианты дают >540 req/s, т.е. ускорение ~3–3.5× относительно тяжёлой FP32‑модели.

---

## Таблица 2. Результаты бенчмарка на CPU (ONNXRuntime, тест IMDB)

Та же выборка IMDB, но инференс выполняется через ONNXRuntime (CPUExecutionProvider) по экспортированным ONNX‑моделям.

| Модель                | Метод    | Accuracy | F1     | ROC-AUC | Loss   | Throughput (req/s) | Avg latency (ms) |
|-----------------------|----------|---------:|-------:|--------:|-------:|-------------------:|-----------------:|
| `optuna_best_fp32`    | –        | 0.8648   | 0.8594 | 0.9160  | 0.5728 | 268.57             | 3.442            |
| `baseline_fp32`       | –        | 0.8415   | 0.8391 | 0.8971  | 0.7224 | 1161.98            | 0.654            |
| `lsq_qat`             | LSQ      | 0.8333   | 0.8404 | 0.8613  | 1.6763 | 1229.61            | 0.619            |
| `pact_qat`            | PACT     | 0.8456   | 0.8437 | 0.8830  | 0.7108 | 1238.58            | 0.621            |
| `apot_qat`            | APoT     | 0.8440   | 0.8445 | 0.8827  | 0.6078 | 1134.63            | 0.665            |
| `qdrop_qat`           | QDrop    | 0.8452   | 0.8440 | 0.8703  | 0.5651 | 1166.55            | 0.652            |
| `adaround_ptq`        | AdaRound | 0.8414   | 0.8390 | 0.8971  | 0.7225 | 1164.05            | 0.648            |

Источник: `results/*onnx_cpu_eval.json`, агрегировано тем же `scripts/compare_cpu_metrics.py` (см. `results/cpu_metrics_summary.csv` и `.md` при запуске с `--inputs "results/*onnx_cpu_eval.json"`).

Наблюдения:

- ONNXRuntime‑инференс для лёгких моделей (`baseline_fp32`, QAT/ PTQ‑варианты) даёт сходную точность и немного лучшую латентность, чем нативный PyTorch.
- Для тяжёлого FP32‑учителя ONNXRuntime ускоряет инференс (3.44 мс против ~5.17 мс в PyTorch), сохраняя близкие метрики качества.

---

## Сводка по скриптам

| Скрипт | Назначение |
|--------|-----------|
| `scripts/run_all.sh` | Последовательно обучает baseline и все квант‑конфиги (предварительно поправьте пути к датасету). |
| `scripts/optuna_lstm_nas.py` | Optuna‑поиск архитектуры LSTM и гиперпараметров; сохраняет лучший конфиг и логи по трекам. |
| `scripts/optuna_lstm_quant.py` | Optuna‑поиск гиперпараметров квантизации. |
| `scripts/export_results.py` | Собирает `results/*.json` в CSV/JSON‑сводку и строит графики. |
| `scripts/compare_cpu_metrics.py` | Читает `*cpu_eval.json`, считает дельты к baseline, пишет CSV/Markdown и печатает таблицу. |
| `scripts/export_all_to_onnx.py` | Экспортирует все модели с `*cpu_eval.json` в `onnx_exports/<run_name>.onnx`. |
| `scripts/onnx_cpu_eval.py` | Бенчмаркает ONNX‑модели на CPU и сохраняет `*_onnx_cpu_eval.json`, совместимые с `compare_cpu_metrics.py`. |

---

## Docker (опционально)

Можно собрать Docker‑образ с нужной версией CUDA/cuDNN (или CPU‑only) и полным Python‑стеком:

```bash
docker build -t lstm-quant:latest -f docker/Dockerfile .
docker run --rm -it -v "$(pwd)":/workspace lstm-quant:latest \
  python -m quant_experiments.train --config configs/quant_lsq.yaml
```

Если используете локальные CSV‑файлы, смонтируйте директорию `data/`. Контейнер пробрасывает `./runs` и `./results` обратно на хост через bind‑mount.

---

## Заметки о воспроизводимости

- Управление случайностью: `experiment.seed` фиксирует сиды Python, NumPy и Torch; `experiment.deterministic: true` выключает cuDNN‑benchmarking.
- Токенизатор сохраняется при обучении и подхватывается при оценке, чтобы словарь и индексация совпадали.
- Градиенты: `training.grad_clip` (по умолчанию 1.0) стабилизирует обучение квантованных моделей (QAT).
- ClearML: задайте `logging.backend: clearml` и заполните `logging.clearml`, чтобы логировать запуски на сервер ClearML (если пакет или сервер отсутствуют — код отработает без падения).

---

## Репозиторий и публикация на GitHub

После того как вы получили нужные результаты (чекпоинты в `runs/`, метрики в `results/`), можно инициализировать Git и выложить код:

```bash
git init
git add .
git commit -m "Initial commit: LSTM quantization pipeline"
git remote add origin git@github.com:<username>/<project>.git
git branch -M main
git push -u origin main
```

---

Вопросы, идеи по улучшению или новые эксперименты — открывайте issue или правьте конфиги/скрипты и заново прогоняйте пайплайн бенчмарков через `scripts/compare_cpu_metrics.py`. Удачной квантизации!

# LSTM-QAT: Quantized IMDB Sentiment Models

This project trains and evaluates an LSTM sentiment classifier on the IMDB reviews dataset and benchmarks a suite of INT8 quantization strategies (LSQ, PACT, APoT, QDrop, AdaRound PTQ). It includes:

- unified training/evaluation code for FP32 and quantized variants,
- Optuna-driven neural architecture search for the FP32 teacher,
- per-model CPU inference benchmarking with latency/throughput metrics,
- comparison utilities (`scripts/compare_cpu_metrics.py`, `scripts/export_results.py`) to build slides-ready tables.

The repository targets PyTorch 2.1+, runs on CPU or CUDA, and supports optional ClearML logging.

---

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# baseline FP32 (small, 1-layer)
python -m quant_experiments.train --config configs/lstm_small.yaml

# best FP32 architecture discovered by Optuna
python -m quant_experiments.train --config results/optuna/lstm_nas_best_config_20251104_002115.yaml

# quantization-aware training
python -m quant_experiments.train --config configs/quant_lsq.yaml
python -m quant_experiments.train --config configs/quant_pact.yaml
python -m quant_experiments.train --config configs/quant_apot.yaml
python -m quant_experiments.train --config configs/quant_qdrop.yaml

# post-training quantization baseline
python -m quant_experiments.train --config configs/quant_adaround.yaml
```

Helper scripts:

```bash
# run baseline + all quant configs in one go (adjust dataset paths first)
./scripts/run_all.sh

# sweep LSTM architecture / optimizer hyper-parameters
python scripts/optuna_lstm_nas.py --trials 360 --epochs 8 --base-config configs/base.yaml

# collate metrics.json files into CSV/PNG charts
python scripts/export_results.py

# aggregate CPU benchmarking logs into CSV + Markdown tables
python scripts/compare_cpu_metrics.py
```

---

## Repository Layout

```
.
├── configs/                     # Baseline + quant YAML configs (with base_config chaining)
├── docker/                      # Dockerfile for fully reproducible runs
├── quant_experiments/           # Training/evaluation/quantization modules
│   ├── data.py                  # IMDB loading (HF or local CSV), tokenization
│   ├── models.py                # SentimentLSTM (standard + gate-level variant)
│   ├── train.py / evaluate.py   # Main CLIs
│   ├── quant/                   # LSQ, PACT, APoT, QDrop, AdaRound strategies
│   └── utils.py                 # Config loader, logging, RNG seeding, helpers
├── results/                     # JSON metrics, Optuna artifacts, comparison tables
├── runs/                        # Saved checkpoints + tokenizers
├── scripts/                     # NAS, export, benchmarking utilities
└── README.md
```

---

## Dataset & Tokenizer

- Default source: HuggingFace `imdb` dataset (`configs/base.yaml` sets `paths.dataset_source: huggingface`). The first run downloads to `.cache/hf_datasets/`; subsequent runs reuse the cache.
- To use a local CSV/Parquet, set `paths.dataset_source: local` and point `paths.dataset_path` / `paths.format` accordingly (expects `text` & `label` columns).
- Tokenizer: simple whitespace/regex tokenizer capped at `vocab_size=20_000`, `max_length=200` (or 400 in the Optuna best config), lowercase normalization, `min_freq=2`. Saved to `runs/<run_name>/tokenizer.npz` and restored automatically.

---

## Training & Evaluation

### Training

- `quant_experiments.train` accepts any YAML config. Configs can reference a `base_config` (see `configs/base.yaml`) so you only override deltas.
- All runs use `experiment.seed` (default 42) and deterministic cuDNN settings for reproducibility.
- Checkpoints + tokenizer snapshots live under `runs/<run_name>/`.
- Metrics history and final results are written to `results/<run_name>.json`.

### Evaluation / CPU Benchmark

To evaluate a checkpoint on the test split and capture CPU latency/throughput:

```bash
python -m quant_experiments.evaluate \
  --config configs/quant_lsq.yaml \
  --checkpoint runs/lsq_qat/best.ckpt \
  --split test

# benchmark inference (saves JSON under results/*cpu_eval.json)
python scripts/compare_cpu_metrics.py \
  --inputs "results/*cpu_eval.json" \
  --baseline optuna_best_fp32
```

The evaluation CLI covers accuracy/F1/ROC-AUC/confusion matrix on any split. CPU benchmarking notebooks/scripts (see `results/*cpu_eval.json`) additionally log:

- total samples & wall-clock time,
- throughput (samples/s),
- average & median per-sample latency.

---

## Optuna NAS & Quantization Configs

- `scripts/optuna_lstm_nas.py` sweeps over `hidden_dim`, `num_layers`, `embed_dim`, `dropout`, `seq_len`, `batch_size`, `lr`, `weight_decay`, `bidirectional`. It writes the best-trial config to `results/optuna/lstm_nas_best_config_<timestamp>.yaml`, which we reuse for the high-accuracy FP32 teacher.
- Quantization configs live under `configs/quant_*.yaml` and only override the `quantization` block plus any method-specific options (e.g., `alpha_init`, `qdrop_p`, `quantize_embedding`). Every strategy plugs into the same `SentimentLSTM` forward path via the adapter classes in `quant_experiments/quant/`.

---

## CPU Benchmark Results (test split, IMDB)

Measured on the cached HF dataset with `num_workers=0` to avoid sandbox restrictions. Throughput is in samples/second; latency is average per sample.

| Model               | Method    | Accuracy | F1     | ROC-AUC | Loss   | Throughput (req/s) | Avg Latency (ms) |
|---------------------|-----------|---------:|-------:|--------:|-------:|-------------------:|-----------------:|
| `optuna_best_fp32`  | –         | 0.8698   | 0.8664 | 0.9425  | 0.3888 | 188.28             | 5.17             |
| `baseline_fp32` (1-layer) | –   | 0.8398   | 0.8390 | 0.9092  | 0.5654 | 624.79             | 1.48             |
| `lsq_qat`           | LSQ       | 0.8400   | 0.8429 | 0.8628  | 0.5620 | 604.26             | 1.53             |
| `pact_qat`          | PACT      | 0.8465   | 0.8453 | 0.9168  | 0.6874 | 541.05             | 1.74             |
| `apot_qat`          | APoT      | 0.8450   | 0.8457 | 0.9187  | 0.4625 | 642.07             | 1.45             |
| `qdrop_qat`         | QDrop     | 0.8431   | 0.8426 | 0.9143  | 0.6786 | 619.34             | 1.51             |
| `adaround_ptq`      | AdaRound  | 0.8397   | 0.8389 | 0.9092  | 0.5654 | 636.18             | 1.46             |

> Source files: `results/*cpu_eval.json`, aggregated via `scripts/compare_cpu_metrics.py` (outputs `results/cpu_metrics_summary.csv` + `.md`).

Key takeaways:

- Optuna’s 3-layer FP32 model delivers the best accuracy/F1 but is ~3× slower on CPU than the quantized variants; use it as the teacher/reference.
- APoT and AdaRound achieve the best speed/accuracy balance (≤1.5 ms per sample at ~0.845 accuracy).
- All INT8 models keep throughput >540 req/s, offering ~3.0–3.5× speedups over the heavy FP32 model.

---

## Scripts Cheat Sheet

| Script | Purpose |
|--------|---------|
| `scripts/run_all.sh` | Sequentially trains baseline + all quant configs (edit dataset paths beforehand). |
| `scripts/optuna_lstm_nas.py` | Runs Optuna NAS/Hyperparameter sweep; saves best config & per-trial logs. |
| `scripts/optuna_lstm_quant.py` | Optuna search focused on quantization hyper-parameters. |
| `scripts/export_results.py` | Collates `results/*.json` metrics, produces CSV/JSON summaries and plots. |
| `scripts/compare_cpu_metrics.py` | Reads `*cpu_eval.json`, computes deltas vs. baseline, exports CSV/Markdown, prints aligned table. |

---

## Docker (optional)

Build a reproducible environment that bundles CUDA/cuDNN (or CPU-only) plus the required Python stack:

```bash
docker build -t lstm-quant:latest -f docker/Dockerfile .
docker run --rm -it -v "$(pwd)":/workspace lstm-quant:latest \
  python -m quant_experiments.train --config configs/quant_lsq.yaml
```

Mount `data/` if you use local CSVs. The container already installs all dependencies and exposes `./runs` and `./results` back to the host via bind mount.

---

## Reproducibility Notes

- RNG control: `experiment.seed` applies to Python, NumPy, and Torch; `experiment.deterministic: true` disables cuDNN benchmarking.
- Tokenizer persistence: saved at train time, reloaded when evaluating to ensure identical vocab mappings.
- Gradients: `training.grad_clip` (default 1.0) stabilizes QAT training.
- ClearML: set `logging.backend: clearml` and populate `logging.clearml` to mirror runs to a server (falls back gracefully if the package/server is missing).

---

## Version Control / GitHub Publishing

After verifying results (checkpoints in `runs/`, metrics in `results/`), initialize Git and push upstream:

```bash
git init
git add .
git commit -m "Initial commit: LSTM quantization pipeline"
git remote add origin git@github.com:<username>/<project>.git
git branch -M main
git push -u origin main
```

---

Questions or improvements? Open an issue or tweak the configs/scripts and re-run the benchmarking pipeline with `scripts/compare_cpu_metrics.py` to update the summary tables. Happy quantizing!

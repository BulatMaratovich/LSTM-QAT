# LSTM INT8 Quantization Experiments on IMDB

This repository hosts a reproducible PyTorch pipeline for experimenting with INT8 quantization of an LSTM sentiment classifier on the IMDB reviews dataset. It implements five quantization strategies side-by-side:

- **LSQ** (Learned Step Size Quantization)
- **PACT** (Parametric Clipping Activation)
- **APoT** (Additive Powers-of-Two)
- **QDrop** (stochastic fake-quant dropout)
- **AdaRound** (post-training quantization baseline)

Every experiment shares the same model architecture, training loop, and evaluation suite, enabling apples-to-apples comparisons. Optional ClearML logging and a Docker workflow make it easy to track runs and reproduce results from scratch.

## Project Layout

```
.
├── quant_experiments/
│   ├── data.py                 # IMDB loading, tokenization, DataLoaders
│   ├── models.py               # Sentiment LSTM (standard + gate-level variant)
│   ├── train.py                # Training entry-point with quantization hooks
│   ├── evaluate.py             # Evaluation CLI + shared metric code
│   ├── utils.py                # Config loading, logging, reproducibility helpers
│   └── quant/                  # Individual quantization strategies
├── configs/                    # YAML configs for model + quant settings
├── scripts/                    # Utility scripts (batch runs, result export)
├── docker/Dockerfile           # Reproducible container runtime
├── requirements.txt            # Python dependencies
└── README.md
```

## Requirements

- Python **3.11+**
- PyTorch (CPU or CUDA); GPU is recommended but optional
- System packages: `build-essential`, `git`, `wget` (installed automatically in Docker)
- Optional: [ClearML](https://clear.ml/) server for experiment logging

## Installation (local environment)

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset Preparation

### Option A — Local file

1. Download the IMDB reviews dataset (CSV or Parquet) from a trusted source. A common choice is the Kaggle “IMDB Dataset of 50K Movie Reviews”.
2. Place the file under `data/` (e.g. `data/imdb.csv`).
3. Keep `paths.dataset_source: local` and set `paths.dataset_path` / `paths.format` to match your file.
4. The loader expects two columns: `text` (review string) and `label` (0/1 sentiment). Adjust `data.text_column` and `data.label_column` in the config if necessary.

### Option B — HuggingFace Datasets

1. Install the 🤗 `datasets` package (already listed in `requirements.txt`).
2. Switch the config to use the hosted IMDB split:

   ```yaml
   paths:
     dataset_source: huggingface
     huggingface:
       name: imdb
       config_name: null
       split_train: train
       split_test: test
   ```

   Add a `cache_dir` entry if you want to control where downloads are stored.
3. The loader will call `load_dataset("imdb")` under the hood, take care of val/test splits, and reuse the same preprocessing pipeline. Internet access is required on the first run (subsequent runs use the cached copy).

The tokenizer is a simple word-index lookup capped at `vocab_size=20000` with padding/truncation to `max_length=200` tokens.

## Running Experiments

Baseline FP32 training:

```bash
python -m quant_experiments.train --config configs/lstm_small.yaml
```

Quantization-aware training (QAT) examples:

```bash
python -m quant_experiments.train --config configs/quant_lsq.yaml
python -m quant_experiments.train --config configs/quant_pact.yaml
python -m quant_experiments.train --config configs/quant_apot.yaml
python -m quant_experiments.train --config configs/quant_qdrop.yaml
```

Post-training quantization (AdaRound) assumes you already trained and saved the FP32 baseline (`runs/fp_baseline/best.ckpt` in the sample config). Update `quantization.base_checkpoint` if your checkpoint lives elsewhere:

```bash
python -m quant_experiments.train --config configs/quant_adaround.yaml
```

Batch all experiments (baseline + 4×QAT + PTQ) via the helper script:

```bash
./scripts/run_all.sh
```

All runs save checkpoints under `runs/<run_name>/` and metrics under `results/`.

## Configuration System

Every YAML file can reference other configs through the `base_config` and `model_config` keys. Typical workflow:

- `configs/base.yaml`: core training hyper-parameters, data paths, optimizer, logging defaults.
- `configs/lstm_small.yaml` / `configs/lstm_big.yaml`: model variants (hidden size, layers, dropout, gate-level toggle).
- `configs/quant_*.yaml`: quantization-specific overrides (method, precision, stochastic settings, AdaRound knobs).

`python -m quant_experiments.train --config ...` resolves dependencies, merges overrides, seeds the RNGs, attaches the requested quantization strategy, and runs the training loop. Gradients are clipped by default (`grad_clip=1.0`), and the best checkpoint is saved automatically.

## Evaluation

Load any saved checkpoint and compute accuracy / ROC-AUC / F1 / confusion matrix:

```bash
python -m quant_experiments.evaluate --config configs/quant_lsq.yaml \
    --checkpoint runs/lsq_qat/best.ckpt --split test
```

Evaluation automatically restores the tokenizer (if persisted during training) and writes JSON summaries to `results/<run>_<split>.json`.

### Aggregating Results & Plotting

Use the export script to collate `results/*.json` into a CSV/JSON summary and generate an accuracy bar plot:

```bash
./scripts/export_results.py
```

Outputs:

- `results/summary.csv`
- `results/summary.json`
- `results/summary_accuracy.png`

## Hyperparameter Search (Optuna)

Use the Optuna NAS helper to sweep LSTM hyperparameters before quantization:

```bash
python scripts/optuna_lstm_nas.py --trials 360 --epochs 8 \
    --base-config configs/base.yaml --output-dir results/optuna
```

The script logs to ClearML (unless `--disable-clearml` is set), writes trial summaries to CSV/JSON under `results/optuna/`, and exports the best configuration as a YAML file that can be plugged into subsequent QAT/PTQ runs.

## ClearML Integration

Set `logging.backend: clearml` inside your config to enable remote experiment tracking:

```yaml
logging:
  backend: clearml
  clearml:
    project_name: lstm-int8-quant
    task_name: lsq_qat_imdb
    tags: [int8, imdb, lsq]
```

If the `clearml` package is missing, the code falls back gracefully with a warning. When active, the trainer logs train/val loss and accuracy, test metrics, and the resolved configuration, as well as the path to the saved checkpoint.

## Expected Metrics (placeholders)

| Run                 | Accuracy | ROC-AUC | F1   | Notes                       |
|---------------------|---------:|--------:|-----:|-----------------------------|
| FP32 Baseline       | 0.877    | 0.942   | 0.870 | Reference LSTM w/o quant    |
| LSQ INT8 QAT        | 0.872    | 0.940   | 0.864 | Learned step-size quantizer |
| PACT INT8 QAT       | 0.868    | 0.936   | 0.860 | Learnable activation clip   |
| APoT INT8 QAT       | 0.865    | 0.931   | 0.857 | Powers-of-two codebook      |
| QDrop INT8 QAT      | 0.870    | 0.938   | 0.861 | Stochastic fake-quant skip  |
| AdaRound INT8 PTQ   | 0.860    | 0.928   | 0.848 | PTQ baseline after FP model |

Values are illustrative placeholders; reproduce with the provided configs for actual numbers.

## Reproducibility Checklist

- Random seeds: Torch, NumPy, and Python `random` are fixed via `experiment.seed` (default 42).
- Deterministic cuDNN ops: `experiment.deterministic: true` disables benchmarking.
- Tokenizer: persisted to `runs/<run>/tokenizer.npz` and restored automatically.
- Training regime: unless stated otherwise, experiments use `seq_len=200`, `batch_size=64`, `hidden_dim=256`, `num_layers=1`, `dropout=0.2` (see `lstm_small.yaml`).
- Quantization scope: LSTM gate linear layers and classifier are quantized; embeddings remain FP unless `quantize_embedding: true` is set.
- Package versions: pinned in `requirements.txt`; Docker image captures the exact environment.

## Docker Workflow

Build and run the default LSQ experiment inside a container:

```bash
docker build -t your-dockerhub-user/lstm-int8-quant:latest -f docker/Dockerfile .
docker run --rm -it -v $(pwd)/data:/workspace/data \
    your-dockerhub-user/lstm-int8-quant:latest
```

Push the image (replace with your Docker Hub handle and authenticated session):

```bash
docker tag your-dockerhub-user/lstm-int8-quant:latest \
    your-dockerhub-user/lstm-int8-quant:0.1.0
docker push your-dockerhub-user/lstm-int8-quant:0.1.0
```

## Next Steps

1. Run `./scripts/run_all.sh` after pointing `paths.dataset_path` to your local IMDB file.
2. Aggregate metrics with `./scripts/export_results.py`.
3. Inspect `results/summary_accuracy.png` or ClearML dashboards for comparisons.
4. Experiment with `configs/lstm_big.yaml` or `quantization.quantize_embedding: true` to explore alternative trade-offs.
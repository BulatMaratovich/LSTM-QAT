#!/usr/bin/env python3
"""Optuna-based hyperparameter search for the IMDB LSTM model."""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import optuna
import pandas as pd
import torch
from optuna.trial import Trial
from torch import nn

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from quant_experiments.data import create_dataloaders
from quant_experiments.evaluate import evaluate_model
from quant_experiments.models import SentimentLSTM
from quant_experiments.utils import ensure_dir, load_config, move_batch_to_device, set_random_seeds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optuna NAS for LSTM on IMDB")
    parser.add_argument("--base-config", default="configs/base.yaml", help="Path to base YAML config")
    parser.add_argument("--study-name", default="lstm_nas", help="Optuna study name")
    parser.add_argument("--storage", default=None, help="Optuna storage URL (e.g., sqlite:///study.db)")
    parser.add_argument("--trials", type=int, default=360, help="Number of Optuna trials")
    parser.add_argument("--epochs", type=int, default=8, help="Epochs per trial")
    parser.add_argument("--output-dir", default="results/optuna", help="Directory for study artifacts")
    parser.add_argument("--disable-clearml", action="store_true", help="Skip ClearML logging even if available")
    parser.add_argument("--clearml-project", default="lstm-int8-quant", help="ClearML project name")
    parser.add_argument("--clearml-task", default="optuna_lstm_nas", help="ClearML task name")
    parser.add_argument("--device", default=None, help="Override device (cpu/cuda)")
    return parser.parse_args()


@dataclass
class TrialResult:
    trial: int
    value: float
    best_epoch: int
    params: Dict[str, Any]
    train_metric: Dict[str, float]
    val_metric: Dict[str, float]
    test_metric: Dict[str, float]
    history: List[Dict[str, Any]]
    duration: float


def create_study(args: argparse.Namespace) -> optuna.study.Study:
    if args.storage:
        return optuna.create_study(
            study_name=args.study_name,
            storage=args.storage,
            direction="maximize",
            load_if_exists=True,
        )
    return optuna.create_study(direction="maximize", study_name=args.study_name)


def sample_hyperparameters(trial: Trial) -> Dict[str, Any]:
    params = {
        "hidden_dim": trial.suggest_categorical("hidden_dim", [128, 192, 256, 384, 512]),
        "num_layers": trial.suggest_categorical("num_layers", [1, 2, 3]),
        "bidirectional": trial.suggest_categorical("bidirectional", [False, True]),
        "embed_dim": trial.suggest_categorical("embed_dim", [128, 256]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "seq_len": trial.suggest_categorical("seq_len", [200, 300, 400]),
        "lr": trial.suggest_float("lr", 3e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-4, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64]),
    }
    return params


def build_trial_config(base_config: Dict[str, Any], params: Dict[str, Any], args: argparse.Namespace, trial_number: int) -> Dict[str, Any]:
    config = copy.deepcopy(base_config)
    experiment_cfg = config.setdefault("experiment", {})
    experiment_cfg["run_name"] = f"optuna_trial_{trial_number}"
    experiment_cfg.setdefault("seed", 42)
    config.setdefault("quantization", {})["method"] = "none"

    model_cfg = config.setdefault("model", {})
    model_cfg.update(
        {
            "hidden_dim": params["hidden_dim"],
            "num_layers": params["num_layers"],
            "bidirectional": params["bidirectional"],
            "embed_dim": params["embed_dim"],
            "dropout": params["dropout"],
            "cell_based": False,
        }
    )

    data_cfg = config.setdefault("data", {})
    data_cfg["batch_size"] = params["batch_size"]
    tokenizer_cfg = data_cfg.setdefault("tokenizer", {})
    tokenizer_cfg["max_length"] = params["seq_len"]

    optimization_cfg = config.setdefault("optimization", {})
    optimization_cfg["lr"] = params["lr"]
    optimization_cfg["weight_decay"] = params["weight_decay"]

    training_cfg = config.setdefault("training", {})
    training_cfg["epochs"] = args.epochs
    training_cfg.setdefault("grad_clip", 1.0)

    paths_cfg = config.setdefault("paths", {})
    paths_cfg.setdefault("results_dir", "results")
    paths_cfg.setdefault("checkpoints_dir", "runs")

    return config


def resolve_device(config: Dict[str, Any], override: Optional[str]) -> torch.device:
    if override:
        requested = torch.device(override)
    else:
        requested = torch.device(config.get("experiment", {}).get("device", "cuda"))
    if requested.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return requested


def train_epoch(model: nn.Module, dataloader, optimizer, device: torch.device, grad_clip: float) -> Dict[str, float]:
    criterion = nn.BCELoss()
    model.train()
    loss_total = 0.0
    correct = 0
    count = 0

    for batch in dataloader:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad()
        outputs = model(batch["input_ids"], batch.get("lengths"))
        loss = criterion(outputs, batch["labels"])
        loss.backward()
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        loss_total += loss.item() * batch["labels"].size(0)
        preds = (outputs >= 0.5).float()
        correct += (preds == batch["labels"]).float().sum().item()
        count += batch["labels"].size(0)

    return {"loss": loss_total / max(count, 1), "accuracy": correct / max(count, 1)}


def run_trial(
    config: Dict[str, Any],
    device: torch.device,
    logger,
    trial: Trial,
) -> TrialResult:
    seed = config.get("experiment", {}).get("seed", 42) + trial.number
    set_random_seeds(seed, deterministic=config.get("experiment", {}).get("deterministic", True))

    train_loader, val_loader, test_loader, tokenizer = create_dataloaders(config, seed=seed)
    config["model"]["vocab_size"] = len(tokenizer.vocab.itos)

    model = SentimentLSTM(**config["model"]).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["optimization"]["lr"],
        weight_decay=config["optimization"].get("weight_decay", 0.0),
        betas=tuple(config["optimization"].get("betas", (0.9, 0.999))),
    )

    grad_clip = config["training"].get("grad_clip", 0.0)
    epochs = config["training"]["epochs"]

    best_val = float("-inf")
    best_epoch = -1
    best_state = None
    best_train_metrics: Dict[str, float] = {}
    best_val_metrics: Dict[str, float] = {}
    history: List[Dict[str, Any]] = []

    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        train_metrics = train_epoch(model, train_loader, optimizer, device, grad_clip)
        val_metrics = evaluate_model(model, val_loader, device)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
            }
        )

        if logger:
            logger.report_scalar("train_loss", f"trial_{trial.number}", iteration=epoch, value=train_metrics["loss"])
            logger.report_scalar("val_loss", f"trial_{trial.number}", iteration=epoch, value=val_metrics["loss"])
            logger.report_scalar("train_accuracy", f"trial_{trial.number}", iteration=epoch, value=train_metrics["accuracy"])
            logger.report_scalar("val_accuracy", f"trial_{trial.number}", iteration=epoch, value=val_metrics["accuracy"])

        if val_metrics["accuracy"] > best_val:
            best_val = val_metrics["accuracy"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_train_metrics = train_metrics
            best_val_metrics = val_metrics

    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics = evaluate_model(model, test_loader, device)
    duration = time.perf_counter() - start_time

    if logger:
        logger.report_scalar("best_val_accuracy", f"trial_{trial.number}", iteration=0, value=best_val)
        logger.report_scalar("test_accuracy", f"trial_{trial.number}", iteration=0, value=test_metrics["accuracy"])

    return TrialResult(
        trial=trial.number,
        value=best_val,
        best_epoch=best_epoch,
        params=copy.deepcopy(config["model"])
        | {
            "batch_size": config["data"]["batch_size"],
            "seq_len": config["data"]["tokenizer"]["max_length"],
            "lr": config["optimization"]["lr"],
            "weight_decay": config["optimization"].get("weight_decay", 0.0),
        },
        train_metric=best_train_metrics,
        val_metric=best_val_metrics,
        test_metric=test_metrics,
        history=history,
        duration=duration,
    )


def main() -> None:
    args = parse_args()
    base_config = load_config(args.base_config)
    output_dir = ensure_dir(args.output_dir)

    task = None
    logger = None
    if not args.disable_clearml:
        try:
            from clearml import Task

            task = Task.init(project_name=args.clearml_project, task_name=args.clearml_task, tags=["optuna", "nas"])
            logger = task.get_logger()
        except ImportError:
            logger = None

    study = create_study(args)
    summaries: List[Dict[str, Any]] = []
    detailed_records: List[Dict[str, Any]] = []

    def objective(trial: Trial) -> float:
        params = sample_hyperparameters(trial)
        config = build_trial_config(base_config, params, args, trial.number)
        device = resolve_device(config, args.device)
        result = run_trial(config, device, logger, trial)

        summary = {
            "trial": result.trial,
            "value": result.value,
            "best_epoch": result.best_epoch,
            "train_loss": result.train_metric.get("loss"),
            "train_accuracy": result.train_metric.get("accuracy"),
            "val_loss": result.val_metric.get("loss"),
            "val_accuracy": result.val_metric.get("accuracy"),
            "test_loss": result.test_metric.get("loss"),
            "test_accuracy": result.test_metric.get("accuracy"),
            "test_f1": result.test_metric.get("f1"),
            "test_roc_auc": result.test_metric.get("roc_auc"),
            "duration_sec": result.duration,
        }
        summary.update({k: v for k, v in result.params.items() if k in {"hidden_dim", "num_layers", "bidirectional", "embed_dim", "dropout", "batch_size", "seq_len", "lr", "weight_decay"}})
        summaries.append(summary)

        detailed_records.append({**summary, "history": result.history})

        trial.set_user_attr("summary", summary)
        trial.set_user_attr("history", result.history)

        return result.value

    study.optimize(objective, n_trials=args.trials)

    df = pd.DataFrame(summaries)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    csv_path = output_dir / f"{args.study_name}_trials_{timestamp}.csv"
    json_path = output_dir / f"{args.study_name}_trials_{timestamp}.json"
    df.to_csv(csv_path, index=False)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(detailed_records, handle, indent=2)

    best_trial = study.best_trial
    best_summary = best_trial.user_attrs.get("summary", {})
    best_params = {k: best_trial.params.get(k) for k in [
        "hidden_dim",
        "num_layers",
        "bidirectional",
        "embed_dim",
        "dropout",
        "batch_size",
        "seq_len",
        "lr",
        "weight_decay",
    ]}

    best_config = {
        "base_config": args.base_config,
        "experiment": {"run_name": "optuna_best"},
        "model": {
            "embed_dim": best_params["embed_dim"],
            "hidden_dim": best_params["hidden_dim"],
            "num_layers": best_params["num_layers"],
            "bidirectional": best_params["bidirectional"],
            "dropout": best_params["dropout"],
            "cell_based": False,
        },
        "data": {
            "batch_size": best_params["batch_size"],
            "tokenizer": {"max_length": best_params["seq_len"]},
        },
        "optimization": {
            "lr": best_params["lr"],
            "weight_decay": best_params["weight_decay"],
        },
    }

    best_config_path = output_dir / f"{args.study_name}_best_config_{timestamp}.yaml"
    with best_config_path.open("w", encoding="utf-8") as handle:
        import yaml

        yaml.safe_dump(best_config, handle, sort_keys=False)

    if task:
        task.connect({"best_summary": best_summary, "best_config_path": str(best_config_path)})
        task.upload_artifact("optuna_trials_csv", str(csv_path))
        task.upload_artifact("optuna_trials_json", str(json_path))
        task.upload_artifact("optuna_best_config", str(best_config_path))

    print("Best trial:")
    print(json.dumps(best_summary, indent=2))
    print(f"Best config saved to {best_config_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Optuna-based hyperparameter tuning for LSTM quantization strategies."""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import optuna
import torch
import yaml
from optuna import Trial
from torch.optim import Adam

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from quant_experiments.data import create_dataloaders
from quant_experiments.evaluate import evaluate_model
from quant_experiments.train import (
    build_model,
    instantiate_strategy,
    load_base_checkpoint,
    train_epoch,
)
from quant_experiments.utils import (
    ensure_dir,
    load_config,
    move_batch_to_device,
    set_random_seeds,
)

QAT_METHODS = {"lsq", "pact", "apot", "qdrop"}
PTQ_METHODS = {"adaround"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optuna HPO for quantized LSTM strategies.")
    parser.add_argument("--base-config", required=True, help="YAML with best LSTM hyperparameters.")
    parser.add_argument(
        "--baseline-checkpoint",
        type=str,
        default=None,
        help="Path to pretrained FP32 checkpoint for warm-start / PTQ calibration.",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="lsq,pact,apot,qdrop,adaround",
        help="Comma-separated list of quantization methods to tune.",
    )
    parser.add_argument("--trials", type=int, default=50, help="Number of Optuna trials per method.")
    parser.add_argument("--epochs", type=int, default=6, help="Training epochs for QAT methods.")
    parser.add_argument("--seed", type=int, default=123, help="Base random seed.")
    parser.add_argument("--device", type=str, default=None, help="Override device (cpu / cuda).")
    parser.add_argument("--study-prefix", type=str, default="quant_hpo", help="Optuna study name prefix.")
    parser.add_argument("--storage", type=str, default=None, help="Optuna storage URI (e.g. sqlite:///quant.db).")
    parser.add_argument("--output-dir", type=str, default="results/quant_hpo", help="Directory for artifacts.")
    parser.add_argument("--prune", action="store_true", help="Enable Optuna median pruning.")
    parser.add_argument(
        "--limit-train",
        type=int,
        default=None,
        help="Optional number of training batches to use per epoch for quick sweeps.",
    )
    return parser.parse_args()


def _copy_config(base_cfg: Dict[str, Any]) -> Dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    cfg.setdefault("quantization", {})
    cfg.setdefault("training", {})
    cfg.setdefault("optimization", {})
    cfg.setdefault("experiment", {})
    cfg.setdefault("paths", {})
    return cfg


def sample_quant_params(method: str, trial: Trial) -> Dict[str, Any]:
    quantize_embedding = trial.suggest_categorical("quantize_embedding", [False, True])
    per_channel = trial.suggest_categorical("per_channel", [False, True])
    if quantize_embedding and per_channel:
        trial.set_user_attr("adjusted_per_channel", True)
        per_channel = False

    params: Dict[str, Any] = {
        "bits": trial.suggest_categorical("bits", [8, 6]),
        "activation_bits": trial.suggest_categorical("activation_bits", [8, 6]),
        "per_channel": per_channel,
        "symmetric": trial.suggest_categorical("symmetric", [True, False]),
        "quantize_embedding": quantize_embedding,
        "cell_based": True,
    }

    if method == "lsq":
        params.update(
            {
                "alpha_init": trial.suggest_float("alpha_init", 2.0, 10.0),
                "activation_symmetric": trial.suggest_categorical("activation_symmetric", [True, False]),
                "activation_per_channel": trial.suggest_categorical("activation_per_channel", [False, True]),
            }
        )
    elif method == "pact":
        params.update(
            {
                "alpha_init": trial.suggest_float("alpha_init", 1.0, 10.0),
                "activation_signed": trial.suggest_categorical("activation_signed", [True, False]),
            }
        )
    elif method == "apot":
        params.update(
            {
                "apot_m": trial.suggest_categorical("apot_m", [1, 2, 3]),
                "apot_k": trial.suggest_categorical("apot_k", [2, 3, 4]),
            }
        )
    elif method == "qdrop":
        params.update(
            {
                "qdrop_p": trial.suggest_float("qdrop_p", 0.05, 0.5),
            }
        )
    elif method == "adaround":
        params.update(
            {
                "rounding_iters": trial.suggest_int("rounding_iters", 400, 1500, step=100),
                "rounding_reg": trial.suggest_float("rounding_reg", 1e-5, 1e-3, log=True),
                "calibrate_steps": trial.suggest_int("calibrate_steps", 64, 512, step=64),
            }
        )
    else:
        raise ValueError(f"Unsupported quantization method: {method}")

    return params


def build_trial_config(
    base_cfg: Dict[str, Any],
    method: str,
    quant_params: Dict[str, Any],
    args: argparse.Namespace,
    trial_number: int,
) -> Dict[str, Any]:
    cfg = _copy_config(base_cfg)
    cfg["experiment"]["run_name"] = f"{method}_trial_{trial_number}"
    cfg["quantization"] = {**cfg.get("quantization", {}), **quant_params, "method": method}

    if method in QAT_METHODS:
        cfg["training"]["epochs"] = args.epochs
        cfg["training"].setdefault("grad_clip", base_cfg.get("training", {}).get("grad_clip", 1.0))
    else:
        cfg["training"]["epochs"] = 0

    if args.baseline_checkpoint:
        cfg["paths"]["base_checkpoint"] = args.baseline_checkpoint
        cfg["quantization"]["base_checkpoint"] = args.baseline_checkpoint

    return cfg


class LimitedLoader:
    def __init__(self, loader, max_batches: int) -> None:
        self.loader = loader
        self.max_batches = max_batches

    def __iter__(self):
        return itertools.islice(iter(self.loader), self.max_batches)

    def __len__(self) -> int:
        try:
            return min(len(self.loader), self.max_batches)
        except TypeError:
            return self.max_batches


def limit_loader(loader, max_batches: int | None):
    if max_batches is None or max_batches <= 0:
        return loader
    return LimitedLoader(loader, max_batches)


def run_qat_trial(
    config: Dict[str, Any],
    device: torch.device,
    trial: Trial,
    seed: int,
    limit_batches: int | None,
) -> Tuple[float, Dict[str, Any]]:
    set_random_seeds(seed)
    train_loader, val_loader, test_loader, tokenizer = create_dataloaders(config, seed=seed)
    config["model"]["vocab_size"] = len(tokenizer.vocab.itos)

    model = build_model(config).to(device)
    load_base_checkpoint(model, config["paths"].get("base_checkpoint"), device)

    strategy = instantiate_strategy(config)
    if strategy is not None:
        model = strategy.attach(model)
        calibrate_steps = config["quantization"].get("calibrate_steps", 0)
        if calibrate_steps > 0 and hasattr(strategy, "calibrate"):
            calibration_data = list(itertools.islice(train_loader, calibrate_steps))
            if calibration_data:
                strategy.calibrate(calibration_data)
            else:
                strategy.calibrate(train_loader)

    optimizer = Adam(
        model.parameters(),
        lr=config["optimization"]["lr"],
        weight_decay=config["optimization"].get("weight_decay", 0.0),
        betas=tuple(config["optimization"].get("betas", (0.9, 0.999))),
    )

    grad_clip = config["training"].get("grad_clip", 0.0)
    epochs = config["training"]["epochs"]
    best_val = float("-inf")
    best_state = None

    history: List[Dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        if limit_batches is not None and limit_batches > 0:
            train_iter = limit_loader(train_loader, limit_batches)
            train_metrics = train_epoch(model, train_iter, optimizer, device, grad_clip, strategy)
        else:
            train_metrics = train_epoch(model, train_loader, optimizer, device, grad_clip, strategy)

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

        trial.report(val_metrics["accuracy"], epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()

        if val_metrics["accuracy"] > best_val:
            best_val = val_metrics["accuracy"]
            best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
        val_metrics = evaluate_model(model, val_loader, device)
        best_val = val_metrics["accuracy"]

    test_metrics = evaluate_model(model, test_loader, device)

    return best_val, {"history": history, "test_metrics": test_metrics}


def run_adaround_trial(
    config: Dict[str, Any],
    device: torch.device,
    trial: Trial,
    seed: int,
    limit_batches: int | None,
) -> Tuple[float, Dict[str, Any]]:
    if not config["quantization"].get("base_checkpoint"):
        raise ValueError("AdaRound requires --baseline-checkpoint (base_checkpoint) to be provided.")

    set_random_seeds(seed)
    train_loader, val_loader, test_loader, tokenizer = create_dataloaders(config, seed=seed)
    config["model"]["vocab_size"] = len(tokenizer.vocab.itos)

    model = build_model(config).to(device)
    load_base_checkpoint(model, config["quantization"]["base_checkpoint"], device)

    strategy = instantiate_strategy(config)
    if strategy is None:
        raise RuntimeError("Failed to instantiate AdaRound strategy.")

    model = strategy.attach(model)

    calibrate_steps = config["quantization"].get("calibrate_steps", 128)
    if limit_batches is not None and limit_batches > 0:
        calibration_loader = limit_loader(train_loader, limit_batches)
        strategy.calibrate(calibration_loader)
    else:
        if calibrate_steps > 0:
            calibration_data = list(itertools.islice(train_loader, calibrate_steps))
            if calibration_data:
                strategy.calibrate(calibration_data)
            else:
                strategy.calibrate(train_loader)
        else:
            strategy.calibrate(train_loader)

    val_metrics = evaluate_model(model, val_loader, device)
    test_metrics = evaluate_model(model, test_loader, device)

    return val_metrics["accuracy"], {"history": [], "test_metrics": test_metrics}


def objective(
    trial: Trial,
    method: str,
    base_cfg: Dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
) -> float:
    quant_params = sample_quant_params(method, trial)
    cfg = build_trial_config(base_cfg, method, quant_params, args, trial.number)
    seed = args.seed + trial.number
    trial.set_user_attr("quant_params", quant_params)
    trial.set_user_attr("config", cfg)

    start = time.perf_counter()
    try:
        if method in QAT_METHODS:
            score, extras = run_qat_trial(cfg, device, trial, seed, args.limit_train)
        else:
            score, extras = run_adaround_trial(cfg, device, trial, seed, args.limit_train)
    except optuna.TrialPruned:
        raise
    except Exception as exc:  # pragma: no cover - robust trial handling
        trial.set_user_attr("exception", repr(exc))
        raise
    finally:
        duration = time.perf_counter() - start
        trial.set_user_attr("duration_sec", duration)

    trial.set_user_attr("extras", extras)
    return score


def main() -> None:
    args = parse_args()

    base_config = load_config(args.base_config)

    device = torch.device(args.device) if args.device else torch.device(
        base_config.get("experiment", {}).get("device", "cuda")
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")

    methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()]
    output_dir = ensure_dir(args.output_dir)

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    pruner = optuna.pruners.MedianPruner() if args.prune else optuna.pruners.NopPruner()

    for method in methods:
        study_name = f"{args.study_prefix}_{method}"
        if args.storage:
            study = optuna.create_study(
                study_name=study_name,
                direction="maximize",
                storage=args.storage,
                load_if_exists=True,
                sampler=sampler,
                pruner=pruner,
            )
        else:
            study = optuna.create_study(
                study_name=study_name,
                direction="maximize",
                sampler=sampler,
                pruner=pruner,
            )

        study.optimize(
            lambda trial: objective(trial, method, base_config, args, device),
            n_trials=args.trials,
            catch=(RuntimeError,),
        )

        best_trial = study.best_trial
        best_cfg = copy.deepcopy(best_trial.user_attrs.get("config", {}))
        best_cfg.setdefault("quantization", {}).update(best_trial.params)
        best_cfg.setdefault("experiment", {})["run_name"] = f"{method}_best"
        best_cfg_path = output_dir / f"{method}_best_config.yaml"
        with best_cfg_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(best_cfg, handle, sort_keys=False)

        trials_df = study.trials_dataframe()
        trials_path = output_dir / f"{method}_trials.csv"
        trials_df.to_csv(trials_path, index=False)

        summary = {
            "method": method,
            "best_trial": best_trial.number,
            "best_value": best_trial.value,
            "params": best_trial.params,
            "test_metrics": best_trial.user_attrs.get("extras", {}).get("test_metrics"),
            "trials_csv": str(trials_path),
        }
        with (output_dir / f"{method}_best_summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)

        print(f"[{method}] Best value = {best_trial.value:.4f} (trial {best_trial.number})")
        print(f"  Params: {best_trial.params}")
        print(f"  Saved config to {best_cfg_path}")


if __name__ == "__main__":
    main()

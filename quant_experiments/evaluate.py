"""Evaluation script for trained models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch import nn

from .data import create_dataloaders, SimpleTokenizer
from .models import SentimentLSTM
from .quant import (
    AdaRoundQuantStrategy,
    APoTQuantStrategy,
    LSQQuantStrategy,
    PACTQuantStrategy,
    QDropQuantStrategy,
)
from .utils import configure_logging, ensure_dir, load_config, move_batch_to_device

STRATEGY_FACTORY = {
    "lsq": LSQQuantStrategy,
    "pact": PACTQuantStrategy,
    "apot": APoTQuantStrategy,
    "qdrop": QDropQuantStrategy,
    "adaround": AdaRoundQuantStrategy,
}


def build_model(config: Dict[str, Any]) -> SentimentLSTM:
    model_cfg = config["model"].copy()
    return SentimentLSTM(**model_cfg)


def instantiate_strategy(config: Dict[str, Any]):
    method = config.get("quantization", {}).get("method", "none")
    if method in ("none", "fp32", None):
        return None
    strategy_cls = STRATEGY_FACTORY.get(method.lower())
    if strategy_cls is None:
        raise ValueError(f"Unsupported quantization method: {method}")
    strategy = strategy_cls(config["quantization"])
    return strategy


def evaluate_model(
    model: nn.Module,
    dataloader,
    device: torch.device,
) -> Dict[str, Any]:
    criterion = nn.BCELoss()
    model.eval()

    probs = []
    labels = []
    losses = []

    with torch.no_grad():
        for batch in dataloader:
            batch = move_batch_to_device(batch, device)
            outputs = model(batch["input_ids"], batch.get("lengths"))
            outputs = torch.nan_to_num(outputs, nan=0.5, posinf=1.0, neginf=0.0)
            outputs = torch.clamp(outputs, 1e-6, 1 - 1e-6)
            loss = criterion(outputs, batch["labels"])
            losses.append(loss.item())
            probs.append(outputs.cpu().numpy())
            labels.append(batch["labels"].cpu().numpy())

    if not probs:
        empty_metrics = {
            "loss": 0.0,
            "accuracy": 0.0,
            "f1": 0.0,
            "roc_auc": 0.0,
            "confusion_matrix": [[0, 0], [0, 0]],
        }
        return empty_metrics

    y_pred = np.concatenate(probs)
    y_true = np.concatenate(labels)
    y_hat = (y_pred >= 0.5).astype(int)

    try:
        roc_auc = float(roc_auc_score(y_true, y_pred))
    except ValueError:
        roc_auc = 0.0

    metrics = {
        "loss": float(np.mean(losses)),
        "accuracy": float(accuracy_score(y_true, y_hat)),
        "f1": float(f1_score(y_true, y_hat, zero_division=0)),
        "roc_auc": roc_auc,
        "confusion_matrix": confusion_matrix(y_true, y_hat).tolist(),
    }
    return metrics


def load_checkpoint_from_path(checkpoint: Path) -> Dict[str, Any]:
    return torch.load(checkpoint, map_location="cpu")


def apply_checkpoint(model: nn.Module, state: Dict[str, Any], device: torch.device) -> None:
    model.load_state_dict(state["model_state"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained quantized model.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Checkpoint file produced during training.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Dataset split to evaluate.",
    )
    args = parser.parse_args()

    configure_logging()
    checkpoint_path = Path(args.checkpoint)
    state = load_checkpoint_from_path(checkpoint_path)

    config = state.get("config") or load_config(args.config)
    seed = config["experiment"].get("seed", 42)

    tokenizer = None
    tokenizer_path = state.get("tokenizer_path")
    if tokenizer_path and Path(tokenizer_path).exists():
        tokenizer = SimpleTokenizer.load(tokenizer_path)

    train_loader, val_loader, test_loader, tokenizer = create_dataloaders(
        config,
        seed=seed,
        tokenizer=tokenizer,
    )
    dataloaders = {"train": train_loader, "val": val_loader, "test": test_loader}
    dataloader = dataloaders[args.split]

    config["model"]["vocab_size"] = len(tokenizer.vocab.itos)
    device = torch.device(config["experiment"].get("device", "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")

    model = build_model(config).to(device)
    strategy = instantiate_strategy(config)
    if strategy is not None:
        strategy.attach(model)

    apply_checkpoint(model, state, device)

    metrics = evaluate_model(model.to(device), dataloader, device)

    results_dir = ensure_dir(config["paths"]["results_dir"])
    run_name = state.get("run_name", config["experiment"].get("run_name", "run"))
    outfile = results_dir / f"{run_name}_{args.split}.json"
    with outfile.open("w", encoding="utf-8") as handle:
        json.dump({"split": args.split, "metrics": metrics}, handle, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

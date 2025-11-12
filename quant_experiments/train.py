"""Training entry-point for quantization experiments."""

from __future__ import annotations

import argparse
import json
import itertools
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.optim import Adam
from tqdm import tqdm

from .data import create_dataloaders
from .evaluate import evaluate_model
from .models import SentimentLSTM
from .quant import (
    AdaRoundQuantStrategy,
    APoTQuantStrategy,
    LSQQuantStrategy,
    PACTQuantStrategy,
    QDropQuantStrategy,
)
from .utils import (
    RunningAverage,
    configure_logging,
    count_parameters,
    ensure_dir,
    init_clearml_task,
    load_config,
    move_batch_to_device,
    save_json,
    set_random_seeds,
)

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


def load_base_checkpoint(model: nn.Module, checkpoint_path: Optional[str], device: torch.device) -> None:
    if not checkpoint_path:
        return
    path = Path(checkpoint_path)
    if not path.exists():
        return
    state = torch.load(path, map_location=device)
    model.load_state_dict(state["model_state"])


def instantiate_strategy(config: Dict[str, Any]):
    method = config.get("quantization", {}).get("method", "none")
    if method in ("none", "fp32", None):
        return None
    strategy_cls = STRATEGY_FACTORY.get(method.lower())
    if strategy_cls is None:
        raise ValueError(f"Unknown quantization method: {method}")
    return strategy_cls(config["quantization"])


def train_epoch(
    model: nn.Module,
    dataloader,
    optimizer,
    device: torch.device,
    grad_clip: float,
    strategy=None,
) -> Dict[str, float]:
    criterion = nn.BCELoss()
    model.train()
    loss_meter = RunningAverage()
    acc_meter = RunningAverage()

    progress = tqdm(dataloader, desc="train", leave=False)
    for batch in progress:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad()
        outputs = model(batch["input_ids"], batch.get("lengths"))
        outputs = torch.nan_to_num(outputs, nan=0.5, posinf=1.0, neginf=0.0)
        outputs = torch.clamp(outputs, 1e-6, 1 - 1e-6)
        loss = criterion(outputs, batch["labels"])
        loss.backward()
        if grad_clip and grad_clip > 0:
            clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if strategy is not None and hasattr(strategy, "step"):
            strategy.step()

        predictions = (outputs >= 0.5).float()
        accuracy = (predictions == batch["labels"]).float().mean()
        loss_meter.update(loss.item(), batch["labels"].size(0))
        acc_meter.update(accuracy.item(), batch["labels"].size(0))
        progress.set_postfix(loss=loss_meter.value, acc=acc_meter.value)

    return {"loss": loss_meter.value, "accuracy": acc_meter.value}


def save_checkpoint(
    model: nn.Module,
    optimizer,
    config: Dict[str, Any],
    tokenizer_path: Optional[Path],
    output_path: Path,
    run_name: str,
) -> None:
    state = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "config": config,
        "run_name": run_name,
        "tokenizer_path": str(tokenizer_path) if tokenizer_path else None,
    }
    torch.save(state, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LSTM quantization experiments.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML configuration file.",
    )
    args = parser.parse_args()

    configure_logging()
    config = load_config(args.config)
    set_random_seeds(config["experiment"].get("seed", 42), config["experiment"].get("deterministic", True))

    device = torch.device(config["experiment"].get("device", "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")

    results_dir = ensure_dir(config["paths"]["results_dir"])
    run_name = config["experiment"].get("run_name", "run")
    output_dir = ensure_dir(Path(config["paths"]["checkpoints_dir"]) / run_name)

    train_loader, val_loader, test_loader, tokenizer = create_dataloaders(
        config,
        seed=config["experiment"].get("seed", 42),
    )
    config["model"]["vocab_size"] = len(tokenizer.vocab.itos)

    model = build_model(config).to(device)
    base_ckpt = config["paths"].get("base_checkpoint")
    if not base_ckpt:
        base_ckpt = config.get("quantization", {}).get("base_checkpoint")
    load_base_checkpoint(model, base_ckpt, device)

    total_params, trainable_params = count_parameters(model)
    print(f"Model parameters: total={total_params:,} trainable={trainable_params:,}")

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

    clearml_task = init_clearml_task(config.get("logging", {}), config)
    logger = clearml_task.get_logger() if clearml_task else None

    epochs = config["training"]["epochs"]
    grad_clip = config["training"].get("grad_clip", 0.0)
    best_val_accuracy = -float("inf")
    best_checkpoint = output_dir / "best.ckpt"
    tokenizer_path = output_dir / "tokenizer.npz"
    tokenizer.save(tokenizer_path)

    history = []
    if epochs == 0:
        val_metrics = evaluate_model(model, val_loader, device)
        history.append({"epoch": 0, "train": {}, "val": val_metrics})
        save_checkpoint(model, optimizer, config, tokenizer_path, best_checkpoint, run_name)
        if logger:
            logger.report_scalar("loss", "val", iteration=0, value=val_metrics["loss"])
            logger.report_scalar("accuracy", "val", iteration=0, value=val_metrics["accuracy"])
    else:
        for epoch in range(1, epochs + 1):
            train_metrics = train_epoch(model, train_loader, optimizer, device, grad_clip, strategy=strategy)
            val_metrics = evaluate_model(model, val_loader, device)

            history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
            print(
                f"Epoch {epoch}: "
                f"train_loss={train_metrics['loss']:.4f} "
                f"train_acc={train_metrics['accuracy']:.3f} "
                f"val_loss={val_metrics['loss']:.4f} "
                f"val_acc={val_metrics['accuracy']:.3f}"
            )

            if logger:
                logger.report_scalar("loss", "train", iteration=epoch, value=train_metrics["loss"])
                logger.report_scalar("loss", "val", iteration=epoch, value=val_metrics["loss"])
                logger.report_scalar("accuracy", "train", iteration=epoch, value=train_metrics["accuracy"])
                logger.report_scalar("accuracy", "val", iteration=epoch, value=val_metrics["accuracy"])

            if val_metrics["accuracy"] > best_val_accuracy:
                best_val_accuracy = val_metrics["accuracy"]
                save_checkpoint(model, optimizer, config, tokenizer_path, best_checkpoint, run_name)

    if best_checkpoint.exists():
        state = torch.load(best_checkpoint, map_location=device)
        model.load_state_dict(state["model_state"])

    test_metrics = evaluate_model(model, test_loader, device)
    print("Test metrics:", json.dumps(test_metrics, indent=2))
    history.append({"test": test_metrics})

    results_path = results_dir / f"{run_name}.json"
    save_json(
        {
            "run_name": run_name,
            "history": history,
            "test": test_metrics,
            "config": config,
            "checkpoint": str(best_checkpoint),
        },
        results_path,
    )

    if logger:
        logger.report_scalar("accuracy", "test", iteration=epochs, value=test_metrics["accuracy"])
        logger.report_scalar("roc_auc", "test", iteration=epochs, value=test_metrics["roc_auc"])
        logger.report_scalar("f1", "test", iteration=epochs, value=test_metrics["f1"])


if __name__ == "__main__":
    main()

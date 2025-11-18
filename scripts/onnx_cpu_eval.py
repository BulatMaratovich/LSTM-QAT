#!/usr/bin/env python3
"""Benchmark ONNX models on CPU and compute accuracy/latency metrics.

This script mirrors the original CPU metrics pipeline but runs inference via
ONNXRuntime instead of PyTorch. It expects:

- ONNX files under ``onnx/<run_name>.onnx`` (exported via ``export_all_to_onnx.py``),
- CPU evaluation JSONs (``results/*cpu_eval.json``) that point to checkpoints.

For each such model, it:
- rebuilds the dataset/tokenizer from the checkpoint config,
- runs ONNX inference on the requested split,
- computes accuracy/F1/ROC-AUC/loss,
- measures throughput and per-sample latency,
- writes ``results/<run_name>_onnx_cpu_eval.json``.
"""

from __future__ import annotations

import argparse
import json
import itertools
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

# Ensure project root is on sys.path when running as a script
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from quant_experiments.data import create_dataloaders, SimpleTokenizer
from quant_experiments.utils import configure_logging, ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CPU benchmark for ONNX-exported models")
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=["results/*cpu_eval.json"],
        help="Glob(s) pointing to CPU evaluation JSON files (with 'checkpoint' field).",
    )
    parser.add_argument(
        "--onnx-dir",
        type=str,
        default="onnx_exports",
        help="Directory where ONNX models are stored (one per run).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Dataset split to evaluate.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Number of warmup batches before timing.",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=None,
        help="Optional override for torch.set_num_threads and ORT intra_op_num_threads.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="results",
        help="Directory to store *_onnx_cpu_eval.json outputs.",
    )
    parser.add_argument(
        "--limit-batches",
        type=int,
        default=None,
        help="Optional cap on number of batches for eval/benchmark (for quick runs).",
    )
    return parser.parse_args()


def collect_files(patterns: Sequence[str]) -> List[Path]:
    files: List[Path] = []
    for pattern in patterns:
        for match in Path().glob(pattern):
            if match.is_file():
                files.append(match)
    if not files:
        raise SystemExit(f"No input files found for patterns: {patterns}")
    return sorted(files)


def load_spec(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text())
    if isinstance(payload, list):
        if not payload:
            raise ValueError(f"Empty list payload in {path}")
        payload = payload[0]
    model_name = payload.get("model", path.stem)
    quant_method = payload.get("quant_method", "none")
    checkpoint = payload.get("checkpoint")
    if not checkpoint:
        raise KeyError(f"'checkpoint' field missing in {path}")
    return {
        "model": model_name,
        "quant_method": quant_method,
        "checkpoint": Path(checkpoint),
    }


def load_config_and_tokenizer(checkpoint: Path) -> Tuple[Dict[str, Any], SimpleTokenizer]:
    state = torch.load(checkpoint, map_location="cpu")
    config = state["config"]

    tokenizer: Optional[SimpleTokenizer] = None  # type: ignore[assignment]
    tokenizer_path = state.get("tokenizer_path")
    if tokenizer_path and Path(tokenizer_path).exists():
        tokenizer = SimpleTokenizer.load(tokenizer_path)

    if tokenizer is None:
        raise RuntimeError(
            f"Tokenizer not found for checkpoint {checkpoint}. "
            "Ensure training saved 'tokenizer_path'."
        )

    return config, tokenizer


def evaluate_onnx_model(
    session: ort.InferenceSession,
    dataloader,
) -> Dict[str, Any]:
    probs: List[np.ndarray] = []
    labels: List[np.ndarray] = []

    # Detect available input names (some exports drop 'lengths' if unused)
    input_names = {inp.name for inp in session.get_inputs()}

    for batch in dataloader:
        input_ids = batch["input_ids"].cpu().numpy().astype(np.int64)
        lengths = batch["lengths"].cpu().numpy().astype(np.int64)
        y_true = batch["labels"].cpu().numpy().astype(np.float32)

        feed = {}
        if "input_ids" in input_names:
            feed["input_ids"] = input_ids
        else:
            # Fallback: try generic first input name
            first = session.get_inputs()[0].name
            feed[first] = input_ids
        if "lengths" in input_names:
            feed["lengths"] = lengths

        outputs = session.run(None, feed)[0]

        outputs = np.asarray(outputs, dtype=np.float32).reshape(-1)
        outputs = np.nan_to_num(outputs, nan=0.5, posinf=1.0, neginf=0.0)
        outputs = np.clip(outputs, 1e-6, 1 - 1e-6)

        probs.append(outputs)
        labels.append(y_true)

    if not probs:
        return {
            "loss": 0.0,
            "accuracy": 0.0,
            "f1": 0.0,
            "roc_auc": 0.0,
            "confusion_matrix": [[0, 0], [0, 0]],
        }

    y_pred = np.concatenate(probs)
    y_true = np.concatenate(labels)
    y_hat = (y_pred >= 0.5).astype(int)

    # Binary cross-entropy loss (to be consistent with PyTorch's BCELoss)
    eps = 1e-6
    loss = -np.mean(
        y_true * np.log(y_pred + eps) + (1.0 - y_true) * np.log(1.0 - y_pred + eps)
    )

    try:
        roc_auc = float(roc_auc_score(y_true, y_pred))
    except ValueError:
        roc_auc = 0.0

    metrics = {
        "loss": float(loss),
        "accuracy": float(accuracy_score(y_true, y_hat)),
        "f1": float(f1_score(y_true, y_hat, zero_division=0)),
        "roc_auc": roc_auc,
        "confusion_matrix": confusion_matrix(y_true, y_hat).tolist(),
    }
    return metrics


def measure_onnx_inference(
    session: ort.InferenceSession,
    dataloader,
    warmup_batches: int = 1,
) -> Dict[str, float]:
    input_names = {inp.name for inp in session.get_inputs()}

    # Warmup (not timed)
    for i, batch in enumerate(dataloader):
        input_ids = batch["input_ids"].cpu().numpy().astype(np.int64)
        lengths = batch["lengths"].cpu().numpy().astype(np.int64)
        feed = {}
        if "input_ids" in input_names:
            feed["input_ids"] = input_ids
        else:
            feed[session.get_inputs()[0].name] = input_ids
        if "lengths" in input_names:
            feed["lengths"] = lengths
        session.run(None, feed)
        if i + 1 >= warmup_batches:
            break

    sample_latencies: List[float] = []
    total_samples = 0
    start_total = time.perf_counter()

    for batch in dataloader:
        input_ids = batch["input_ids"].cpu().numpy().astype(np.int64)
        lengths = batch["lengths"].cpu().numpy().astype(np.int64)
        batch_size = input_ids.shape[0]

        feed = {}
        if "input_ids" in input_names:
            feed["input_ids"] = input_ids
        else:
            feed[session.get_inputs()[0].name] = input_ids
        if "lengths" in input_names:
            feed["lengths"] = lengths

        t0 = time.perf_counter()
        session.run(None, feed)
        dt = time.perf_counter() - t0

        per_sample = dt / max(batch_size, 1)
        sample_latencies.extend([per_sample] * batch_size)
        total_samples += batch_size

    total_time = time.perf_counter() - start_total
    throughput = float(total_samples) / max(total_time, 1e-9)
    avg_latency = float(sum(sample_latencies) / max(len(sample_latencies), 1))
    median_latency = float(statistics.median(sample_latencies)) if sample_latencies else 0.0

    return {
        "total_samples": float(total_samples),
        "total_time_sec": float(total_time),
        "throughput_samples_per_sec": float(throughput),
        "avg_latency_sec_per_sample": float(avg_latency),
        "median_latency_sec_per_sample": float(median_latency),
    }


def main() -> None:
    configure_logging()
    args = parse_args()

    if args.num_threads and args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    files = collect_files(args.inputs)
    specs = [load_spec(path) for path in files]

    onnx_dir = Path(args.onnx_dir)
    out_dir = ensure_dir(args.out_dir)

    results: List[Dict[str, Any]] = []

    for spec in specs:
        model_name = spec["model"]
        quant_method = spec["quant_method"]
        checkpoint = spec["checkpoint"]

        onnx_path = onnx_dir / f"{model_name}.onnx"
        if not onnx_path.exists():
            print(f"[warn] ONNX file not found for model '{model_name}': {onnx_path}. Skipping.")
            continue

        print(f"[onnx-eval] Model={model_name}, checkpoint={checkpoint}, onnx={onnx_path}")

        config, tokenizer = load_config_and_tokenizer(checkpoint)
        seed = config["experiment"].get("seed", 42)
        # Force single-process dataloading to avoid permission issues in sandboxes
        config.setdefault("data", {})["num_workers"] = 0

        train_loader, val_loader, test_loader, _ = create_dataloaders(
            config,
            seed=seed,
            tokenizer=tokenizer,
        )
        loaders = {"train": train_loader, "val": val_loader, "test": test_loader}
        dataloader = loaders[args.split]
        if args.limit_batches and args.limit_batches > 0:
            dataloader = itertools.islice(dataloader, args.limit_batches)

        sess_options = ort.SessionOptions()
        if args.num_threads and args.num_threads > 0:
            sess_options.intra_op_num_threads = args.num_threads
        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )

        metrics = evaluate_onnx_model(session, dataloader)
        inference_stats = measure_onnx_inference(session, dataloader, warmup_batches=args.warmup)

        payload: Dict[str, Any] = {
            "model": model_name,
            "quant_method": quant_method,
            "checkpoint": str(checkpoint),
            "device": "cpu-onnx",
            "split": args.split,
            "metrics": metrics,
            "inference": inference_stats,
        }

        out_path = Path(out_dir) / f"{model_name}_onnx_cpu_eval.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        print(f"[onnx-eval] Saved metrics to {out_path}")
        results.append(payload)

    if not results:
        print("[onnx-eval] No models evaluated (no ONNX files found or all skipped).")
    else:
        print(f"[onnx-eval] Finished evaluating {len(results)} ONNX models.")


if __name__ == "__main__":
    main()

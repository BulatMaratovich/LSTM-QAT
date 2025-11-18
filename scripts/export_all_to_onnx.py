#!/usr/bin/env python3
"""Export trained LSTM models (FP32 + fake-quant) to ONNX.

By default this script scans ``results/*cpu_eval.json`` (the same files used
to build the CPU metrics table) and exports an ONNX file per model under
``onnx/``:

    onnx/<run_name>.onnx

These ONNX files can then be benchmarked with an ONNXRuntime-based script.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch

# Ensure project root is on sys.path when running as a script
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from quant_experiments.models import SentimentLSTM
from quant_experiments.quant import (
    AdaRoundQuantStrategy,
    APoTQuantStrategy,
    LSQQuantStrategy,
    PACTQuantStrategy,
    QDropQuantStrategy,
)
from quant_experiments.utils import ensure_dir

# Prefer newer dynamo exporter if available (more tolerant to control flow)
try:  # PyTorch >= 2.1
    from torch.onnx import dynamo_export  # type: ignore
except Exception:  # pragma: no cover - fallback handled below
    dynamo_export = None


STRATEGY_FACTORY = {
    "lsq": LSQQuantStrategy,
    "pact": PACTQuantStrategy,
    "apot": APoTQuantStrategy,
    "qdrop": QDropQuantStrategy,
    "adaround": AdaRoundQuantStrategy,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export trained models to ONNX")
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
        help="Directory to store exported ONNX models.",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=13,
        help="ONNX opset version to use for export.",
    )
    return parser.parse_args()


def require_onnx() -> None:
    try:
        import onnx  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "onnx is not installed. Please install onnx + onnxscript:\n"
            "  pip install onnx onnxscript\n"
            "Then re-run this export script."
        ) from exc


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
    # Support both single-record and list-of-records formats.
    if isinstance(payload, list):
        if not payload:
            raise ValueError(f"Empty list payload in {path}")
        payload = payload[0]
    model_name = payload.get("model", path.stem)
    quant_method = payload.get("quant_method", "none")
    checkpoint = payload.get("checkpoint")
    if not checkpoint:
        raise KeyError(f"'checkpoint' field missing in {path}")
    return {"model": model_name, "quant_method": quant_method, "checkpoint": Path(checkpoint)}


def _fix_state_dict_shapes(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Patch legacy checkpoints where running_min/max were saved as scalars instead of shape [1]."""
    patched: Dict[str, Any] = {}
    for key, value in state_dict.items():
        if isinstance(value, torch.Tensor) and value.dim() == 0 and ("running_min" in key or "running_max" in key):
            patched[key] = value.reshape(1)
        else:
            patched[key] = value
    return patched


def _mark_quantizers_initialized(module: torch.nn.Module) -> None:
    """Force quantizer 'initialized' buffers to True to avoid fill_ tracing issues."""
    for m in module.modules():
        if hasattr(m, "initialized") and isinstance(getattr(m, "initialized"), torch.Tensor):
            tensor = getattr(m, "initialized")
            with torch.no_grad():
                tensor.detach_().fill_(True)


def build_model_from_config(config: Dict[str, Any]) -> SentimentLSTM:
    model_cfg = config["model"].copy()
    return SentimentLSTM(**model_cfg)


def instantiate_strategy(config: Dict[str, Any]):
    method = config.get("quantization", {}).get("method", "none")
    if method in ("none", "fp32", None):
        return None
    strategy_cls = STRATEGY_FACTORY.get(str(method).lower())
    if strategy_cls is None:
        raise ValueError(f"Unsupported quantization method for ONNX export: {method}")
    return strategy_cls(config["quantization"])


def export_single(checkpoint: Path, onnx_path: Path, opset: int) -> None:
    state = torch.load(checkpoint, map_location="cpu")
    config = state["config"]

    device = torch.device("cpu")
    model = build_model_from_config(config).to(device)

    strategy = instantiate_strategy(config)
    if strategy is not None:
        strategy.attach(model)

    fixed_state = _fix_state_dict_shapes(state["model_state"])
    model.load_state_dict(fixed_state, strict=False)
    model.eval()

    # Use max_length from tokenizer config to build a representative dummy input.
    tokenizer_cfg = config.get("data", {}).get("tokenizer", {})
    max_length = int(tokenizer_cfg.get("max_length", 200))
    dummy_ids = torch.zeros(1, max_length, dtype=torch.long)
    dummy_lengths = torch.full((1,), max_length, dtype=torch.long)

    # Fallback: avoid pack_padded_sequence during export for fused LSTM variant,
    # since ONNX export of pack/unpack is fragile. We replace forward with a
    # padding-aware but unpacked version only for this temporary model instance.
    if not getattr(model, "cell_based", False):
        def _forward_no_pack(input_ids, lengths=None):
            embeddings = model.embedding_dropout(model.embedding(input_ids))
            outputs, (hidden, _) = model.recurrent(embeddings)
            final_hidden = (
                torch.cat((hidden[-2], hidden[-1]), dim=1)
                if model.bidirectional
                else hidden[-1]
            )
            logits = model.classifier(model.classifier_dropout(final_hidden))
            probabilities = model.activation(logits).squeeze(-1)
            return probabilities

        model.forward = _forward_no_pack  # type: ignore[assignment]

    # Initialize quantizers / LSQ scale params by running a dry forward
    with torch.no_grad():
        _ = model(dummy_ids, dummy_lengths)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    # Try dynamo_export first (handles control flow like pack_padded better),
    # fall back to classic torch.onnx.export if unavailable.
    if dynamo_export is not None:
        try:
            exported = dynamo_export(
                model,
                dummy_ids,
                dummy_lengths,
                dynamic_shapes={
                    "input_ids": {0: "batch", 1: "seq"},
                    "lengths": {0: "batch"},
                },
            )
            exported.save(onnx_path)
            print(f"[export:dynamo] Saved ONNX model to {onnx_path}")
            return
        except Exception as exc:  # pragma: no cover - fallback path
            print(f"[warn] dynamo_export failed ({exc}); falling back to torch.onnx.export")

    torch.onnx.export(
        model,
        (dummy_ids, dummy_lengths),
        onnx_path,
        input_names=["input_ids", "lengths"],
        output_names=["probabilities"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "lengths": {0: "batch"},
            "probabilities": {0: "batch"},
        },
        opset_version=opset,
        training=torch.onnx.TrainingMode.EVAL,
        do_constant_folding=False,
    )
    print(f"[export] Saved ONNX model to {onnx_path}")


def main() -> None:
    require_onnx()
    args = parse_args()
    onnx_dir = ensure_dir(args.onnx_dir)

    files = collect_files(args.inputs)
    specs = [load_spec(path) for path in files]

    for spec in specs:
        model_name = spec["model"]
        checkpoint = spec["checkpoint"]
        onnx_path = onnx_dir / f"{model_name}.onnx"
        print(f"[export] Model={model_name}, checkpoint={checkpoint} -> {onnx_path}")
        export_single(checkpoint, onnx_path, opset=args.opset)


if __name__ == "__main__":
    main()

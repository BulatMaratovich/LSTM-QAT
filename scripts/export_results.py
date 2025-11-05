#!/usr/bin/env python3
"""Aggregate experiment outputs into a tabular summary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

RESULTS_DIR = Path("results")
SUMMARY_CSV = RESULTS_DIR / "summary.csv"
SUMMARY_JSON = RESULTS_DIR / "summary.json"
SUMMARY_PLOT = RESULTS_DIR / "summary_accuracy.png"


def load_result(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def collect_runs() -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    for json_path in sorted(RESULTS_DIR.glob("*.json")):
        data = load_result(json_path)
        if "test" not in data:
            continue
        metrics = data["test"]
        runs.append(
            {
                "run_name": data.get("run_name", json_path.stem),
                "accuracy": metrics.get("accuracy"),
                "roc_auc": metrics.get("roc_auc"),
                "f1": metrics.get("f1"),
                "loss": metrics.get("loss"),
                "source": json_path.name,
            }
        )
    return runs


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    runs = collect_runs()
    if not runs:
        print("No summarized experiment results found in results/ directory.")
        return

    frame = pd.DataFrame(runs)
    frame.to_csv(SUMMARY_CSV, index=False)
    frame.to_json(SUMMARY_JSON, orient="records", indent=2)
    print(f"Wrote {len(frame)} rows to {SUMMARY_CSV} and {SUMMARY_JSON}.")

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(8, 4))
    sns.barplot(data=frame, x="run_name", y="accuracy", color="#4472C4")
    plt.title("INT8 Quantization Accuracy on IMDB")
    plt.ylabel("Accuracy")
    plt.xlabel("Run")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(SUMMARY_PLOT, dpi=200)
    print(f"Saved accuracy plot to {SUMMARY_PLOT}")


if __name__ == "__main__":
    main()

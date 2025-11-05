#!/usr/bin/env bash
set -euo pipefail

# Optional extra arguments to forward to the trainer, e.g. --config override
EXTRA_ARGS=("$@")

CONFIGS=(
  "configs/lstm_small.yaml"
  "configs/quant_lsq.yaml"
  "configs/quant_pact.yaml"
  "configs/quant_apot.yaml"
  "configs/quant_qdrop.yaml"
  "configs/quant_adaround.yaml"
)

for config in "${CONFIGS[@]}"; do
  echo "Running experiment with ${config}"
  python -m quant_experiments.train --config "${config}" "${EXTRA_ARGS[@]}"
done

#!/usr/bin/env bash
set -euo pipefail

# Convenience wrapper around the unified CLI.
# Usage:
#   bash scripts/run_all.sh configs/default_cpu.yaml
#   bash scripts/run_all.sh configs/default_colab_gpu.yaml

CONFIG="${1:-configs/default_cpu.yaml}"

echo "[run_all.sh] Using config: ${CONFIG}"
python -m src.cli run_all --config "${CONFIG}"
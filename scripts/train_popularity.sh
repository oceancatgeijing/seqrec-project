#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${1:-configs/popularity.yaml}"

python -m src.trainers.run_baseline --config "${CONFIG_PATH}"

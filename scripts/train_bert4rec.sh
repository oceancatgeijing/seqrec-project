#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${1:-configs/bert4rec.yaml}"

python -m src.trainers.train --config "${CONFIG_PATH}"

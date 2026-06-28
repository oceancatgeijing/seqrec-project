#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${1:-configs/sasrec.yaml}"

python -m src.trainers.train --config "${CONFIG_PATH}"

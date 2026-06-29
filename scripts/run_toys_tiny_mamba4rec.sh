#!/usr/bin/env bash
set -e

echo "[run_toys_tiny_mamba4rec] Training Mamba4Rec tiny configuration"
python -m src.trainers.train --config configs/toys_mamba4rec_tiny.yaml

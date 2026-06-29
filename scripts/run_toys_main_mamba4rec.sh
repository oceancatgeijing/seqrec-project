#!/usr/bin/env bash
set -e

echo "[run_toys_main_mamba4rec] Training Mamba4Rec main configuration"
python -m src.trainers.train --config configs/toys_mamba4rec_main.yaml

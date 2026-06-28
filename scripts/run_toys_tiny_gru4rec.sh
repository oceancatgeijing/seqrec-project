#!/usr/bin/env bash
set -e

echo "[toys_tiny_gru4rec] Running GRU4Rec tiny"
python -m src.trainers.train --config configs/toys_gru4rec_tiny.yaml
echo "[toys_tiny_gru4rec] Done. Metrics: results/toys_tiny_gru4rec/metrics.json"

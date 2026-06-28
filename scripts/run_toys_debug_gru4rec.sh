#!/usr/bin/env bash
set -e

echo "[toys_debug_gru4rec] Running GRU4Rec debug"
python -m src.trainers.train --config configs/toys_gru4rec_debug.yaml
echo "[toys_debug_gru4rec] Done. Metrics: results/toys_debug_gru4rec/metrics.json"

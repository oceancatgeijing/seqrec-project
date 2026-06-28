#!/usr/bin/env bash
set -e

echo "[toys_debug_sasrec] Running SASRec debug"
python -m src.trainers.train --config configs/toys_sasrec_debug.yaml
echo "[toys_debug_sasrec] Done. Metrics: results/toys_debug_sasrec/metrics.json"

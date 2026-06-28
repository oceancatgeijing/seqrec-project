#!/usr/bin/env bash
set -e

echo "[toys_tiny_sasrec] Running SASRec tiny"
python -m src.trainers.train --config configs/toys_sasrec_tiny.yaml
echo "[toys_tiny_sasrec] Done. Metrics: results/toys_tiny_sasrec/metrics.json"

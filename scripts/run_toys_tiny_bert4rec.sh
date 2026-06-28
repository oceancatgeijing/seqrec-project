#!/usr/bin/env bash
set -e

echo "[toys_tiny_bert4rec] Running BERT4Rec tiny"
python -m src.trainers.train --config configs/toys_bert4rec_tiny.yaml
echo "[toys_tiny_bert4rec] Done. Metrics: results/toys_tiny_bert4rec/metrics.json"

#!/usr/bin/env bash
set -e

echo "[toys_debug_bert4rec] Running BERT4Rec debug"
python -m src.trainers.train --config configs/toys_bert4rec_debug.yaml
echo "[toys_debug_bert4rec] Done. Metrics: results/toys_debug_bert4rec/metrics.json"

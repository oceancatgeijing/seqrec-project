#!/usr/bin/env bash
set -e

echo "[beauty_sasrec_debug_ce] Running SASRec CE debug with full ranking"
python -m src.trainers.train --config configs/beauty_sasrec_debug_ce.yaml
echo "[beauty_sasrec_debug_ce] Done. Metrics: results/beauty_debug_sasrec_ce/metrics.json"

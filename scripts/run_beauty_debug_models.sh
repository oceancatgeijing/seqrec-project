#!/usr/bin/env bash
set -e

echo "[beauty_debug_models] Running GRU4Rec debug"
python -m src.trainers.train --config configs/beauty_gru4rec_debug.yaml

echo "[beauty_debug_models] Running SASRec debug"
python -m src.trainers.train --config configs/beauty_sasrec_debug.yaml

echo "[beauty_debug_models] Running BERT4Rec debug"
python -m src.trainers.train --config configs/beauty_bert4rec_debug.yaml

echo "[beauty_debug_models] Collecting available results"
python scripts/collect_beauty_debug_results.py
echo "[beauty_debug_models] Done"

#!/usr/bin/env bash
set -e

echo "[toys_main_models] Running GRU4Rec main"
python -m src.trainers.train --config configs/toys_gru4rec_main.yaml

echo "[toys_main_models] Running SASRec main"
python -m src.trainers.train --config configs/toys_sasrec_main.yaml

echo "[toys_main_models] Running BERT4Rec main"
python -m src.trainers.train --config configs/toys_bert4rec_main.yaml

echo "[toys_main_models] Collecting available results"
python scripts/collect_toys_main_results.py
echo "[toys_main_models] Done"

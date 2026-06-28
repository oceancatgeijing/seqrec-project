#!/usr/bin/env bash
set -e

echo "[toys_tiny_models] Running GRU4Rec tiny"
bash scripts/run_toys_tiny_gru4rec.sh

echo "[toys_tiny_models] Running SASRec tiny"
bash scripts/run_toys_tiny_sasrec.sh

echo "[toys_tiny_models] Running BERT4Rec tiny"
bash scripts/run_toys_tiny_bert4rec.sh

echo "[toys_tiny_models] Collecting available results"
python scripts/collect_toys_tiny_results.py
echo "[toys_tiny_models] Done"

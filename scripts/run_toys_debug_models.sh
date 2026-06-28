#!/usr/bin/env bash
set -e

echo "[toys_debug_models] Running GRU4Rec debug"
bash scripts/run_toys_debug_gru4rec.sh

echo "[toys_debug_models] Running SASRec debug"
bash scripts/run_toys_debug_sasrec.sh

echo "[toys_debug_models] Running BERT4Rec debug"
bash scripts/run_toys_debug_bert4rec.sh

echo "[toys_debug_models] Collecting available results"
python scripts/collect_toys_debug_results.py
echo "[toys_debug_models] Done"

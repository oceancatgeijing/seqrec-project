#!/usr/bin/env bash
set -e

echo "[beauty_all_debug] Step 1/5: download"
bash scripts/download_beauty.sh

echo "[beauty_all_debug] Step 2/5: preprocess"
bash scripts/run_beauty_preprocess.sh

echo "[beauty_all_debug] Step 3/5: baselines"
bash scripts/run_beauty_baselines.sh

echo "[beauty_all_debug] Step 4/5: debug neural models"
bash scripts/run_beauty_debug_models.sh

echo "[beauty_all_debug] Step 5/5: collect summary"
python scripts/collect_beauty_debug_results.py

echo "[beauty_all_debug] Done. Summary: results/beauty_debug_summary.csv and results/beauty_debug_summary.md"

#!/usr/bin/env bash
set -e

echo "[toys_main_all] Step 1/5: download"
bash scripts/download_toys.sh

echo "[toys_main_all] Step 2/5: preprocess"
bash scripts/run_toys_preprocess.sh

echo "[toys_main_all] Step 3/5: baselines"
bash scripts/run_toys_baselines.sh

echo "[toys_main_all] Step 4/5: neural models"
bash scripts/run_toys_main_models.sh

echo "[toys_main_all] Step 5/5: collect summary"
python scripts/collect_toys_main_results.py

echo "[toys_main_all] Done. Summary: results/toys_main_summary.csv and results/toys_main_summary.md"

#!/usr/bin/env bash
set -e

echo "[toys_tiny_all] Step 1/3: baselines"
bash scripts/run_toys_tiny_baselines.sh

echo "[toys_tiny_all] Step 2/3: tiny neural models"
bash scripts/run_toys_tiny_models.sh

echo "[toys_tiny_all] Step 3/3: collect summary"
python scripts/collect_toys_tiny_results.py

echo "[toys_tiny_all] Done. Summary: results/toys_tiny_summary.csv and results/toys_tiny_summary.md"

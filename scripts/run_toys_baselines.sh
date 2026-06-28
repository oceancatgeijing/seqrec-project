#!/usr/bin/env bash
set -e

echo "[toys_baselines] Running Popularity"
python -m src.trainers.run_baseline --config configs/toys_popularity_main.yaml

echo "[toys_baselines] Running ItemCF"
python -m src.trainers.run_baseline --config configs/toys_itemcf_main.yaml

echo "[toys_baselines] Collecting available results"
python scripts/collect_toys_main_results.py
echo "[toys_baselines] Done"

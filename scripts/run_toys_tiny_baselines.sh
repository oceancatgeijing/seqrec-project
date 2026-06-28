#!/usr/bin/env bash
set -e

echo "[toys_tiny_baselines] Running Popularity tiny"
python -m src.trainers.run_baseline --config configs/toys_popularity_tiny.yaml

echo "[toys_tiny_baselines] Running ItemCF tiny"
python -m src.trainers.run_baseline --config configs/toys_itemcf_tiny.yaml

echo "[toys_tiny_baselines] Collecting available results"
python scripts/collect_toys_tiny_results.py
echo "[toys_tiny_baselines] Done"

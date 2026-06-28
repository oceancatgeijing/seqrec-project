#!/usr/bin/env bash
set -e

echo "[beauty_baselines] Running Popularity"
python -m src.trainers.run_baseline --config configs/beauty_popularity.yaml

echo "[beauty_baselines] Running ItemCF"
python -m src.trainers.run_baseline --config configs/beauty_itemcf.yaml

echo "[beauty_baselines] Collecting available results"
python scripts/collect_beauty_debug_results.py
echo "[beauty_baselines] Done"

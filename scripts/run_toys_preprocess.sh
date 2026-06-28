#!/usr/bin/env bash
set -e

echo "[toys_preprocess] Preprocessing Amazon Toys and Games 5-core"
python -m src.datasets.preprocess --config configs/toys_popularity_main.yaml
echo "[toys_preprocess] Done. Stats: data/processed_toys/dataset_stats.json"

#!/usr/bin/env bash
set -e

echo "[beauty_preprocess] Preprocessing Amazon All Beauty 5-core"
python -m src.datasets.preprocess --config configs/beauty_popularity.yaml
echo "[beauty_preprocess] Done. Stats: data/processed_beauty/dataset_stats.json"

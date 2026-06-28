#!/usr/bin/env bash
set -euo pipefail

rm -f results/baselines.csv

python scripts/_run_experiment.py \
  --model popularity \
  --base-config configs/popularity.yaml \
  --name popularity_baseline \
  --output-dir results/baselines/popularity \
  --csv results/baselines.csv

python scripts/_run_experiment.py \
  --model itemcf \
  --base-config configs/itemcf.yaml \
  --name itemcf_baseline \
  --output-dir results/baselines/itemcf \
  --csv results/baselines.csv

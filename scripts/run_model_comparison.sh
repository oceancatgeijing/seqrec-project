#!/usr/bin/env bash
set -euo pipefail

rm -f results/model_comparison.csv

for model in popularity itemcf gru4rec sasrec bert4rec; do
  python scripts/_run_experiment.py \
    --model "${model}" \
    --base-config "configs/${model}.yaml" \
    --name "model_comparison_${model}" \
    --output-dir "results/model_comparison/${model}" \
    --csv results/model_comparison.csv
done

#!/usr/bin/env bash
set -euo pipefail

rm -f results/ablation_position_embedding.csv

for model in sasrec bert4rec; do
  for position_embedding in none learnable sinusoidal; do
    python scripts/_run_experiment.py \
      --model "${model}" \
      --base-config "configs/${model}.yaml" \
      --name "ablation_position_embedding_${model}_${position_embedding}" \
      --output-dir "results/ablation_position_embedding/${model}_${position_embedding}" \
      --csv results/ablation_position_embedding.csv \
      --set "model.position_embedding=${position_embedding}" \
      --tag "position_embedding=${position_embedding}"
  done
done

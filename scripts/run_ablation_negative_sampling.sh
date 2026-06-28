#!/usr/bin/env bash
set -euo pipefail

rm -f results/ablation_negative_sampling.csv

for model in gru4rec sasrec; do
  for strategy in random popular mixed; do
    python scripts/_run_experiment.py \
      --model "${model}" \
      --base-config "configs/${model}.yaml" \
      --name "ablation_negative_sampling_${model}_${strategy}" \
      --output-dir "results/ablation_negative_sampling/${model}_${strategy}" \
      --csv results/ablation_negative_sampling.csv \
      --set "training.loss_type=bce" \
      --set "training.negative_sampling_strategy=${strategy}" \
      --tag "negative_sampling_strategy=${strategy}"
  done
done

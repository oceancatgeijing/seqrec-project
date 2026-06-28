#!/usr/bin/env bash
set -euo pipefail

rm -f results/ablation_loss.csv

for model in gru4rec sasrec; do
  for loss_type in bce bpr ce; do
    python scripts/_run_experiment.py \
      --model "${model}" \
      --base-config "configs/${model}.yaml" \
      --name "ablation_loss_${model}_${loss_type}" \
      --output-dir "results/ablation_loss/${model}_${loss_type}" \
      --csv results/ablation_loss.csv \
      --set "training.loss_type=${loss_type}" \
      --tag "loss_type=${loss_type}"
  done
done

python scripts/_run_experiment.py \
  --model bert4rec \
  --base-config configs/bert4rec.yaml \
  --name ablation_loss_bert4rec_ce \
  --output-dir results/ablation_loss/bert4rec_ce \
  --csv results/ablation_loss.csv \
  --set "training.loss_type=ce" \
  --tag "loss_type=ce"

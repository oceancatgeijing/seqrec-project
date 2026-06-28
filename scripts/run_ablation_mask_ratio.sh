#!/usr/bin/env bash
set -euo pipefail

rm -f results/ablation_mask_ratio.csv

for mask_ratio in 0.1 0.2 0.4 0.6; do
  python scripts/_run_experiment.py \
    --model bert4rec \
    --base-config configs/bert4rec.yaml \
    --name "ablation_mask_ratio_bert4rec_${mask_ratio}" \
    --output-dir "results/ablation_mask_ratio/bert4rec_${mask_ratio}" \
    --csv results/ablation_mask_ratio.csv \
    --set "model.mask_ratio=${mask_ratio}" \
    --tag "mask_ratio=${mask_ratio}"
done

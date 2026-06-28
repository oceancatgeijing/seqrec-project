#!/usr/bin/env bash
set -euo pipefail

rm -f results/ablation_seq_len.csv

for model in gru4rec sasrec bert4rec; do
  for seq_len in 10 20 50 100; do
    python scripts/_run_experiment.py \
      --model "${model}" \
      --base-config "configs/${model}.yaml" \
      --name "ablation_seq_len_${model}_${seq_len}" \
      --output-dir "results/ablation_seq_len/${model}_${seq_len}" \
      --csv results/ablation_seq_len.csv \
      --set "data.max_seq_len=${seq_len}" \
      --tag "max_seq_len=${seq_len}"
  done
done

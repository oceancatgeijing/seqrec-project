#!/usr/bin/env bash
set -euo pipefail

CSV_PATH="results/rerank_category_diversity.csv"
MODELS="${MODELS:-sasrec bert4rec}"

rm -f "${CSV_PATH}"

for model in ${MODELS}; do
  python scripts/_run_experiment.py \
    --model "${model}" \
    --base-config "configs/${model}.yaml" \
    --name "rerank_category_diversity_${model}" \
    --output-dir "results/rerank_category_diversity/${model}" \
    --csv "${CSV_PATH}" \
    --set "evaluation.rerank.category_diversity=true" \
    --set "evaluation.rerank.category_diversity_weight=0.05" \
    --tag "category_diversity=true"
done

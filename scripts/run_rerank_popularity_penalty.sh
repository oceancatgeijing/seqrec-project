#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-sasrec}"
BASE_CONFIG="${BASE_CONFIG:-configs/${MODEL}.yaml}"
CSV_PATH="results/rerank_popularity_penalty.csv"

rm -f "${CSV_PATH}"

for alpha in 0 0.01 0.05 0.1; do
  python scripts/_run_experiment.py \
    --model "${MODEL}" \
    --base-config "${BASE_CONFIG}" \
    --name "rerank_popularity_penalty_${MODEL}_${alpha}" \
    --output-dir "results/rerank_popularity_penalty/${MODEL}_${alpha}" \
    --csv "${CSV_PATH}" \
    --set "evaluation.rerank.popularity_penalty_alpha=${alpha}" \
    --tag "alpha=${alpha}"
done

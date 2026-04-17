#!/bin/bash
set -e

MODELS=("logreg" "rf" "extratrees" "knn" "svm")
SEARCH_METHODS=("topk_mean" "greedy" "greedy_diverse" "beam" "regret_greedy" "submodular_coverage" "family_constrained")

META_DIR="./outputs/02_meta"
PORTFOLIO_DIR="./outputs/03_portfolio"
METRIC="balanced_accuracy"
K_VALUES=(2 3 4 6 8 10 12)
BASE_OUTDIR="./outputs"

for model in "${MODELS[@]}"; do
  echo "========================================"
  echo "Running model: $model"
  echo "========================================"

  python scripts/04_feature_driven_pipeline_recommender.py \
    --meta-dir "$META_DIR" \
    --portfolio-dir "$PORTFOLIO_DIR" \
    --metric "$METRIC" \
    --model "$model" \
    --search-methods "${SEARCH_METHODS[@]}" \
    --k-values "${K_VALUES[@]}" \
    --outdir "${BASE_OUTDIR}/04_feature_recommender_${model}"
done

echo "All runs completed."

#!/usr/bin/env bash
# Phase 2c: full-scale5-seed sweep (server / long run). Override data root:
#   export EXTRA_DATA_ROOT="$HOME/Desktop/PhD_Desktop/data_large"
set -euo pipefail
cd "$(dirname "$0")"
EXTRA_ROOT="${EXTRA_DATA_ROOT:-$HOME/Desktop/PhD_Desktop/data_large}"

for seed in 42 123 456 789 2024; do
  python3 train_real_data.py \
    --config configs/filterbank_attention.yaml \
    --model-type filterbank_attention \
    --epochs 50 --num-train 800 --num-test 5 \
    --holdout-per-category 2 \
    --filterbank-K 16 \
    --pretrain-filterbank --fb-init-topk --trainable-filters \
    --temperature-anneal \
    --hybrid-residual --hybrid-adaptive-scale \
    --hybrid-scale-mu 0.05 --hybrid-scale-init 0.2 \
    --hybrid-energy-cap 1.0 --hybrid-scale-max 1.0 \
    --run-fxlms --run-mm-fxlms \
    --chunk-stride 512 --low-freq-weight 2.0 --grad-accum 2 \
    --extra-data-root "$EXTRA_ROOT" \
    --extra-scenarios 400 \
    --seed "$seed" \
    --save-dir "outputs/ieee_v2_seed${seed}"
done

python3 src/experiments/run_paper_evaluation.py \
  --seeds 42 123 456 789 2024 \
  --model-type filterbank_attention \
  --run-dir-contains ieee_v2_seed \
  --output outputs/ieee_v2_aggregated

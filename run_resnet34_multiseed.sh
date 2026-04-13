#!/usr/bin/env bash
set -euo pipefail

SEEDS=(42 2024 3407)
EPOCHS=30
PATIENCE=10
BATCH=384

for SEED in "${SEEDS[@]}"; do
  echo "=== Training ResNet34 seed ${SEED} ==="
  python3 -u train_overlap_digits_resnet34.py \
    --epochs "${EPOCHS}" \
    --patience "${PATIENCE}" \
    --batch-size "${BATCH}" \
    --seed "${SEED}" \
    --checkpoint-path "best_model_resnet34_seed${SEED}.pt" \
    --submission-path "submission_resnet34_seed${SEED}.csv"

  echo "=== TTA for seed ${SEED} ==="
  python3 -u train_overlap_digits_resnet34_tta.py \
    --checkpoint "best_model_resnet34_seed${SEED}.pt" \
    --batch-size 1024 \
    --seed "${SEED}" \
    --submission-path "submission_resnet34_tta_seed${SEED}.csv"
done

#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-python}"
SEEDS_TEXT="${SEEDS:-0 1 2 3 4}"
HYBRID_GAMMAS_TEXT="${HYBRID_GAMMAS:-0.1 1 10 100}"
read -r -a SEED_VALUES <<< "$SEEDS_TEXT"
read -r -a HYBRID_GAMMAS <<< "$HYBRID_GAMMAS_TEXT"

for load in 1 2; do
  for gamma in "${HYBRID_GAMMAS[@]}"; do
    gamma_token="${gamma//./p}"
    "$PYTHON_BIN" -m experiments.energy.run_pyepo_cpr \
      --methods spo \
      --load "$load" \
      --seeds "${SEED_VALUES[@]}" \
      --spo-mse-gamma "$gamma" \
      --gradient-combiner sum \
      --learning-rate 0.9 \
      --epochs 20 \
      --batch-size 128 \
      --validate-every 5 \
      --lr-scheduler-steps-per-epoch 1 \
      --threads 1 \
      --resume \
      --skip-cpr \
      --output-dir \
        "results/energy_paper_alternatives/load${load}/hybrid_gamma${gamma_token}"
  done

  "$PYTHON_BIN" -m experiments.energy.run_pyepo_cpr \
    --methods spo \
    --load "$load" \
    --seeds "${SEED_VALUES[@]}" \
    --spo-mse-gamma 1 \
    --gradient-combiner cagrad \
    --cagrad-alpha 0.5 \
    --cagrad-rescale 1 \
    --learning-rate 0.9 \
    --epochs 20 \
    --batch-size 128 \
    --validate-every 1 \
    --lr-scheduler-steps-per-epoch 1 \
    --threads 1 \
    --resume \
      --skip-cpr \
      --output-dir \
        "results/energy_paper_alternatives/load${load}/cagrad_gamma1"
done

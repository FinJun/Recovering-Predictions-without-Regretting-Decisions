#!/bin/bash
set -u
cd "$(dirname "$0")/.."

mkdir -p logs/gradient_surgery

env \
  PROBS="sp ks" \
  METHODS="spo" \
  DEGREES="8" \
  SEEDS="${SEEDS:-0 1 2 3 4}" \
  ALPHAS="${ALPHAS:-1.0}" \
  CPR="0" \
  CUDA_VISIBLE_DEVICES="${SURGERY_GPU:-0}" \
  GRADIENT_SURGERY=cagrad \
  CAGRAD_C="${CAGRAD_C:-0.4}" \
  RESULT_ROOT=results/combined_cagrad \
  bash scripts/run_combined_sweep.sh \
  > logs/gradient_surgery/cagrad.log 2>&1

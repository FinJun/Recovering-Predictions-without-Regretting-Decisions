#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-python}"
SEEDS_TEXT="${SEEDS:-0 1 2 3 4}"
read -r -a SEED_VALUES <<< "$SEEDS_TEXT"

run_dfl() {
  local load="$1"
  local method="$2"
  local learning_rate="$3"
  shift 3

  "$PYTHON_BIN" -m experiments.energy.run_pyepo_cpr \
    --methods "$method" \
    --load "$load" \
    --seeds "${SEED_VALUES[@]}" \
    --learning-rate "$learning_rate" \
    --epochs 20 \
    --batch-size 128 \
    --validate-every 1 \
    --lr-scheduler-steps-per-epoch 1 \
    --n-cal 276 \
    --lam 0.001 \
    --threads 1 \
    --resume \
    --output-dir "results/energy_load${load}_cpr" \
    "$@"
}

for load in 1 2; do
  run_dfl "$load" spo 0.9
  run_dfl "$load" dbb 0.1
  run_dfl "$load" pfyl 0.5
  if [[ "$load" == 1 ]]; then
    run_dfl "$load" pear 0.1 \
      --pear-forward-smoothing 0.05 --pear-ni-eta 0
    run_dfl "$load" lava 0.5 \
      --lava-basis-cap 250 \
      --lava-cache-dir results/energy_pyepo/cache/lava_load1
  else
    run_dfl "$load" pear 0.5 \
      --pear-forward-smoothing 0.05 --pear-ni-eta 0
    run_dfl "$load" lava 0.1 \
      --lava-basis-cap 250 \
      --lava-cache-dir results/energy_pyepo/cache/lava_load2_tnp250
  fi
done

for load in 1 2; do
  "$PYTHON_BIN" -m experiments.energy.run_pyepo_cpr \
    --methods mse \
    --load "$load" \
    --seeds "${SEED_VALUES[@]}" \
    --learning-rate 0.7 \
    --epochs 30 \
    --batch-size 128 \
    --validate-every 1 \
    --lr-scheduler-steps-per-epoch 1 \
    --mse-checkpoint-metric mse \
    --skip-cpr \
    --threads 1 \
    --resume \
    --output-dir \
      "results/energy_mse_30ep_lr07_valmse_5seed/load${load}"
done

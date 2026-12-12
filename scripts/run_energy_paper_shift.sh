#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-python}"

"$PYTHON_BIN" -m experiments.energy.run_allmethod_server_state_shift \
  --loads 1 2 \
  --seeds 0 1 2 3 4 \
  --methods spo dbb pfyl pear lava \
  --rho 0.5 \
  --workers 4 \
  --threads 1 \
  --output-dir results/energy_allmethod_server_state_shift_rho05

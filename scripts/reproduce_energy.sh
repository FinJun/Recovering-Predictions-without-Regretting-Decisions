#!/bin/bash
set -u
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
export PYTHONPATH="$ROOT:$ROOT/pkg"
. scripts/common.sh

STAGES="${STAGES:-check main shift alternatives figures}"
SEEDS="${SEEDS:-0 1 2 3 4}"
GAMMAS="${GAMMAS:-0.1 1.0 10.0 100.0}"
LOADS="${LOADS:-1 2}"
LOGDIR="${LOGDIR:-logs/energy}"
mkdir -p "$LOGDIR"

echo "########## Energy experiments start $(date) ##########"
echo "  stages=[$STAGES]"
echo "  seeds=[$SEEDS] loads=[$LOADS] gammas=[$GAMMAS]"
echo "  logs -> $LOGDIR"

if has_stage check; then
  check_environment || { echo "  environment check failed; stopping."; exit 1; }
  check_energy_data || {
    echo "  the pinned LTR-PredOpt files ship under third_party/ltr-predopt/;"
    echo "  pass --source-root to point at your own clone instead. Stopping."
    exit 1
  }
  run_stage tests python -m pytest tests/test_energy_pyepo.py \
    tests/test_energy_ltr_cpr.py -q
fi

if has_stage main; then
  run_stage energy_main env SEEDS="$SEEDS" bash scripts/run_energy_paper_main.sh
fi

if has_stage shift; then
  run_stage energy_shift bash scripts/run_energy_paper_shift.sh
fi

if has_stage alternatives; then
  run_stage energy_alternatives env SEEDS="$SEEDS" HYBRID_GAMMAS="$GAMMAS" \
    bash scripts/run_energy_paper_alternatives.sh
fi

if has_stage figures; then
  banner "figures and tables"
  (
    set -e
    if ls results/energy_load1_cpr/*_manifest.json > /dev/null 2>&1; then
      python analyze/collect_energy_paper_results.py
    else
      echo "no raw energy runs under results/energy_load*_cpr;" \
           "drawing from existing results/paper_energy aggregates, if any."
      echo "run the main, shift and alternatives stages to rebuild them."
    fi
    for load in $LOADS; do
      python scripts/plot_alternatives.py --energy "$load" --base spo \
        --gammas $GAMMAS
      python scripts/plot_alternatives.py --energy "$load" --base spo \
        --gammas $GAMMAS --break-x \
        --out "figures/fig_alternatives_energy_load${load}_spo_broken"
    done
    python scripts/plot_alternatives.py --legend-only --legend-case title
    python scripts/plot_shift_bars.py --energy --no-original --no-legend \
      --no-axis-labels --fixed-canvas --stem-prefix fig_shift_grid
  ) > "$LOGDIR/figures.log" 2>&1
  rc=$?
  echo "  figures rc=$rc  -> $LOGDIR/figures.log"
  record figures "$rc"
fi

print_status
ENERGY_FIGURES="fig_alternatives_energy_load1_spo fig_alternatives_energy_load2_spo
  fig_alternatives_energy_load1_spo_broken fig_alternatives_energy_load2_spo_broken"
echo "  trained runs   : $(ls results/energy_pyepo/*_manifest.json 2>/dev/null | wc -l)"
echo "  shift runs     : $(ls results/energy_allmethod_server_state_shift_rho05/*_manifest.json 2>/dev/null | wc -l)"
echo "  collected csv  : $(ls results/paper_energy/*.csv 2>/dev/null | wc -l)"
echo "  energy figures : $(count_figures "$ENERGY_FIGURES") / $(count "$ENERGY_FIGURES")"
echo "########## Energy experiments end $(date) ##########"

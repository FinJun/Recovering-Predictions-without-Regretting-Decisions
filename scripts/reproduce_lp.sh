#!/bin/bash
set -u
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
export PYTHONPATH="$ROOT:$ROOT/pkg"
. scripts/common.sh

STAGES="${STAGES:-check baselines indist shift hybrid figures}"
SEEDS="${SEEDS:-0 1 2 3 4}"
DEGREES="${DEGREES:-2 4 6 8}"
METHODS="${METHODS:-mse spo dbb pfyl projection lava}"
ALPHAS="${ALPHAS:-0.001 0.01 0.1 1.0 10.0}"
GAMMAS="${GAMMAS:-0.1 1.0 10.0 100.0}"
LOGDIR="${LOGDIR:-logs/lp}"
mkdir -p "$LOGDIR"

echo "########## LP experiments start $(date) ##########"
echo "  stages=[$STAGES]"
echo "  seeds=[$SEEDS] degrees=[$DEGREES] methods=[$METHODS]"
echo "  logs -> $LOGDIR"

if has_stage check; then
  check_environment || { echo "  environment check failed; stopping."; exit 1; }
  run_stage tests python -m pytest tests/test_cpr.py -q
fi

if has_stage baselines; then
  run_stage baselines env SEEDS="$SEEDS" DEGREES="$DEGREES" METHODS="$METHODS" \
    bash scripts/run_lp.sh
fi

if has_stage indist; then
  banner "indist: CPR on the trained baselines"
  ( BASES="$METHODS" PROBS="sp" DEGREES="$DEGREES" \
      bash scripts/run_cpr.sh "$SEEDS"
    BASES="$METHODS" PROBS="ks" DEGREES="$DEGREES" NO_BACKTRACK=1 \
      bash scripts/run_cpr.sh "$SEEDS"
  ) > "$LOGDIR/indist.log" 2>&1
  rc=$?
  echo "  indist rc=$rc  ($(grep -ac '^\[CPR\]' "$LOGDIR/indist.log") cells attempted)"
  grep -a '^\[FAIL\]' "$LOGDIR/indist.log" | head -20
  record indist "$rc"

  banner "indist: artifact audit"
  python scripts/verify_cpr_artifacts.py results/lp \
    --expect-probs sp ks --expect-bases $METHODS \
    --expect-degrees $DEGREES --expect-seeds $SEEDS \
    2>&1 | tee "$LOGDIR/indist_audit.log"
fi

if has_stage shift; then
  run_stage shift env BASES="$METHODS" DEGREES="$DEGREES" PROBS="sp ks" \
    bash scripts/run_cpr_shift.sh "$SEEDS"
fi

if has_stage hybrid; then
  run_stage hybrid env PROBS="sp ks" METHODS="spo" DEGREES=8 SEEDS="$SEEDS" \
    ALPHAS="$ALPHAS" CPR=1 bash scripts/run_combined_sweep.sh
  run_stage surgery env ALPHAS=1.0 bash scripts/run_gradient_surgery_sweep.sh
fi

if has_stage figures; then
  banner "figures and tables"
  (
    set -e
    python analyze/latex_tables.py
    python analyze/export_shift_bars.py

    python scripts/export_alternatives_data.py
    python scripts/plot_alternatives.py --prob sp --deg 8 --base spo \
      --gammas $GAMMAS --break-x
    python scripts/plot_alternatives.py --prob ks --deg 8 --base spo \
      --gammas $GAMMAS
    python scripts/plot_alternatives.py --legend-only --legend-case title
    python scripts/plot_shift_bars.py
    if [ -f fig_ks_spo_shared_gradient_interference.csv ]; then
      python scripts/plot_gradient_interference.py
    else
      echo "fig_ks_spo_shared_gradient_interference.csv absent; skipping Figure 1."
    fi
    python scripts/plot_shift_bars.py --no-original --no-legend \
      --no-axis-labels --fixed-canvas --stem-prefix fig_shift_grid
    python scripts/plot_shift_bars.py --legend-only
    if ls figures/fig_shift_grid_energy_load*.png > /dev/null 2>&1; then
      python scripts/compose_shift_grid.py
    else
      echo "energy shift panels absent; run reproduce_energy.sh, then rerun" \
           "this stage to compose figures/fig_shift_3x1."
    fi
  ) > "$LOGDIR/figures.log" 2>&1
  rc=$?
  echo "  figures rc=$rc  -> $LOGDIR/figures.log"
  record figures "$rc"
fi

print_status
expected=$(( 2 * $(count "$METHODS") * $(count "$DEGREES") * $(count "$SEEDS") ))
LP_FIGURES="fig_alternatives_sp_d8_spo fig_alternatives_ks_d8_spo
  fig_alternatives_legend constraint_shift_sp_d8
  fig_gradient_interference fig_shift_3x1"
echo "  baseline runs : $(count_cells 'results/lp/@prob_@method_d@deg_seed@seed.csv') / $expected"
echo "  CPR cells     : $(count_cells 'results/lp/@prob_cpr_@method_d@deg_seed@seed.csv') / $expected"
echo "  shift json    : $(count_cells 'results/constraint_shift/cprshift_@prob_@method_d@deg_seed@seed.json') / $expected"
echo "  LP figures    : $(count_figures "$LP_FIGURES") / $(count "$LP_FIGURES")"
echo "########## LP experiments end $(date) ##########"

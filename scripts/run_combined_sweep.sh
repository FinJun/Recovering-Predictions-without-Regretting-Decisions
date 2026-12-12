#!/bin/bash
set -u
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
export PYTHONPATH="$ROOT:$ROOT/pkg"

PROBS="${PROBS:-sp ks}"
METHODS="${METHODS:-spo pfyl dbb lava projection}"
DEGREES="${DEGREES:-2 4 6 8}"
SEEDS="${SEEDS:-0 1 2 3 4}"
ALPHAS="${ALPHAS:-0.001 0.01 0.1 1.0 10.0}"
RESULT_ROOT="${RESULT_ROOT:-results/combined}"
CPR="${CPR:-0}"
CPR_EXTRA="${CPR_EXTRA:-}"
SELECT_ON="${SELECT_ON:-}"
GRADIENT_SURGERY="${GRADIENT_SURGERY:-none}"
CAGRAD_C="${CAGRAD_C:-0.4}"
TRAIN_EXTRA=""
[ -n "$SELECT_ON" ] && TRAIN_EXTRA="--select-on $SELECT_ON"
[ "$GRADIENT_SURGERY" = "none" ] || \
  TRAIN_EXTRA="$TRAIN_EXTRA --gradient-surgery $GRADIENT_SURGERY"
[ "$GRADIENT_SURGERY" = "cagrad" ] && \
  TRAIN_EXTRA="$TRAIN_EXTRA --cagrad-c $CAGRAD_C"

echo "=== combined-loss sweep: probs=[$PROBS] methods=[$METHODS] deg=[$DEGREES] alphas=[$ALPHAS] surgery=$GRADIENT_SURGERY cpr=$CPR ==="
echo "=== start $(date +%H:%M:%S) ==="
n=0
for a in $ALPHAS; do
  for prob in $PROBS; do
    for method in $METHODS; do
      sd="$RESULT_ROOT/${method}_a${a}"
      mkdir -p "$sd/models"
      for deg in $DEGREES; do
        for seed in $SEEDS; do
          out="$sd/${prob}_${method}_d${deg}_seed${seed}.csv"
          if [ -f "$out" ]; then
            echo "[skip train] $out"
          else
            n=$((n+1))
            echo "[$n] a=$a $prob $method d$deg s$seed  $(date +%H:%M:%S)"
            python -m experiments.lp.run \
              --prob "$prob" --method "$method" --deg "$deg" --seed "$seed" \
              --epsilon 0.0 --mse_coef "$a" --save_dir "$sd" $TRAIN_EXTRA 2>&1 \
              | grep -aE "Regret:|Error|Traceback" || true
          fi

          [ "$CPR" = "1" ] || continue
          cout="$sd/${prob}_cpr_${method}_d${deg}_seed${seed}.csv"
          [ -f "$cout" ] && { echo "[skip cpr] $cout"; continue; }
          bt=""; [ "$prob" = "ks" ] && bt="--no_backtrack"
          echo "[cpr] a=$a $prob $method d$deg s$seed  $(date +%H:%M:%S)"
          python -m experiments.lp.run_cpr \
            --prob "$prob" --deg "$deg" --seed "$seed" --base_method "$method" \
            --model_dir "$sd/models" --save_dir "$sd" $bt $CPR_EXTRA 2>&1 \
            | grep -aE "regret|MSE|Error|Traceback" || true
        done
      done
    done
  done
done
echo "=== combined-loss sweep done $(date +%H:%M:%S), $n train runs ==="

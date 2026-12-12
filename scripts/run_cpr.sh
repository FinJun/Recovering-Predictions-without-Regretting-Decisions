#!/bin/bash
set -u
cd "$(dirname "$0")/.."

SEEDS="${1:-0 1 2 3 4}"
DEGREES="${DEGREES:-2 4 6 8}"
PROBS="${PROBS:-sp ks}"
BASES="${BASES:-projection spo pfyl mse}"
SAVE_DIR="${SAVE_DIR:-results/lp}"
MODEL_DIR="${MODEL_DIR:-$SAVE_DIR/models}"
ABLATION="${ABLATION:-0}"
CPR_SOLVER="${CPR_SOLVER:-osqp}"
CPR_FORMULATION="${CPR_FORMULATION:-working-set}"
NO_BACKTRACK="${NO_BACKTRACK:-0}"
EPS="${EPS:-1e-6}"
ALPHA="${ALPHA:-}"
LAM="${LAM:-}"
N_CAL="${N_CAL:-}"
CAL_SPLIT="${CAL_SPLIT:-}"
EXTRA="--eps $EPS"
[ "$NO_BACKTRACK" = "1" ] && EXTRA="$EXTRA --no_backtrack"
[ -n "$ALPHA" ] && EXTRA="$EXTRA --alpha $ALPHA"
[ -n "$LAM" ] && EXTRA="$EXTRA --lam $LAM"
[ -n "$N_CAL" ] && EXTRA="$EXTRA --n_cal $N_CAL"
[ -n "$CAL_SPLIT" ] && EXTRA="$EXTRA --cal_split $CAL_SPLIT"

mkdir -p "$SAVE_DIR"
FAILED=""
echo "=== CPR sweep: probs=[$PROBS] degrees=[$DEGREES] seeds=[$SEEDS] bases=[$BASES] ablation=$ABLATION solver=$CPR_SOLVER formulation=$CPR_FORMULATION alpha=[${ALPHA:-cli-default}] save_dir=$SAVE_DIR ==="

for prob in $PROBS; do
  for deg in $DEGREES; do
    for base in $BASES; do
      for seed in $SEEDS; do
        ckpt="$MODEL_DIR/${prob}_${base}_d${deg}_seed${seed}.pt"
        if [ ! -f "$ckpt" ]; then
          echo "[skip] no checkpoint: $ckpt"; continue
        fi
        out="$SAVE_DIR/${prob}_cpr_${base}_d${deg}_seed${seed}.csv"
        if [ -f "$out" ]; then
          echo "[skip] exists: $out"; continue
        fi
        echo "[CPR] $prob base=$base deg=$deg seed=$seed"
        if ! python -m experiments.lp.run_cpr \
          --prob "$prob" --deg "$deg" --seed "$seed" --base_method "$base" \
          --model_dir "$MODEL_DIR" --save_dir "$SAVE_DIR" --cpr-solver "$CPR_SOLVER" \
          --cpr-formulation "$CPR_FORMULATION" $EXTRA; then
          echo "[FAIL] $prob base=$base deg=$deg seed=$seed"
          FAILED="$FAILED $prob/$base/d$deg/s$seed"
          continue
        fi

        if [ "$ABLATION" = "1" ]; then
          outa="$SAVE_DIR/${prob}_mseft_${base}_d${deg}_seed${seed}.csv"
          if [ ! -f "$outa" ]; then
            echo "[MSEFT-ablation] $prob base=$base deg=$deg seed=$seed"
            if ! python -m experiments.lp.run_cpr \
              --prob "$prob" --deg "$deg" --seed "$seed" --base_method "$base" \
              --unconstrained --model_dir "$MODEL_DIR" --save_dir "$SAVE_DIR" \
              --cpr-solver "$CPR_SOLVER" --eps "$EPS" \
              --cpr-formulation "$CPR_FORMULATION"; then
              echo "[FAIL] mseft $prob base=$base deg=$deg seed=$seed"
              FAILED="$FAILED mseft:$prob/$base/d$deg/s$seed"
            fi
          fi
        fi
      done
    done
  done
done
if [ -n "$FAILED" ]; then
  echo "=== CPR sweep done WITH FAILURES ==="
  for f in $FAILED; do echo "  [FAIL] $f"; done
  exit 1
fi
echo "=== CPR sweep done ==="

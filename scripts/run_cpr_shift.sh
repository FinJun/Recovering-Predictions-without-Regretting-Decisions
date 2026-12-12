#!/bin/bash
set -u
cd "$(dirname "$0")/.."

SEEDS="${1:-0 1 2 3 4}"
DEGREES="${DEGREES:-2 4 6 8}"
PROBS="${PROBS:-sp ks}"
BASES="${BASES:-mse spo dbb pfyl projection lava}"
CPR_DIR="${CPR_DIR:-results/lp}"
SAVE_DIR="${SAVE_DIR:-results/constraint_shift}"
MODEL_DIR="${MODEL_DIR:-results/lp/models}"
N_TEST="${N_TEST:-250}"

mkdir -p "$SAVE_DIR"
FAILED=""
echo "=== CPR shift sweep: probs=[$PROBS] deg=[$DEGREES] seeds=[$SEEDS] bases=[$BASES] cpr_dir=$CPR_DIR ==="

for prob in $PROBS; do
  for deg in $DEGREES; do
    for base in $BASES; do
      for seed in $SEEDS; do
        ckpt="$MODEL_DIR/${prob}_${base}_d${deg}_seed${seed}.pt"
        [ -f "$ckpt" ] || { echo "[skip] no ckpt $ckpt"; continue; }
        out="$SAVE_DIR/cprshift_${prob}_${base}_d${deg}_seed${seed}.json"
        [ -f "$out" ] && { echo "[skip] exists $out"; continue; }
        echo "[SHIFT] $prob base=$base deg=$deg seed=$seed"
        if ! python -m experiments.constraint_shift.run_cpr_shift \
          --prob "$prob" --deg "$deg" --seed "$seed" --base_method "$base" \
          --n_test "$N_TEST" --model_dir "$MODEL_DIR" --cpr_dir "$CPR_DIR" \
          --save_dir "$SAVE_DIR"; then
          echo "[FAIL] $prob base=$base deg=$deg seed=$seed"
          FAILED="$FAILED $prob/$base/d$deg/s$seed"
        fi
      done
    done
  done
done
if [ -n "$FAILED" ]; then
  echo "=== CPR shift sweep done WITH FAILURES ==="
  for f in $FAILED; do echo "  [FAIL] $f"; done
  exit 1
fi
echo "=== CPR shift sweep done ==="

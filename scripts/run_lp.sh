#!/bin/bash
set -u
cd "$(dirname "$0")/.."

METHODS="${METHODS:-mse spo dbb pfyl projection lava}"
SEEDS="${SEEDS:-0 1 2 3 4}"
DEGREES="${DEGREES:-2 4 6 8}"
PROBS="${PROBS:-sp ks}"
SAVE_DIR="${SAVE_DIR:-results/lp}"
FORCE="${FORCE:-0}"

mkdir -p "$SAVE_DIR"

echo "=== LP baselines: probs=[$PROBS] methods=[$METHODS] deg=[$DEGREES] seeds=[$SEEDS] ==="
echo "=== save_dir=$SAVE_DIR  start $(date +%H:%M:%S) ==="
n=0
skipped=0
FAILED=""
for prob in $PROBS; do
  for deg in $DEGREES; do
    for method in $METHODS; do
      for seed in $SEEDS; do
        out="$SAVE_DIR/${prob}_${method}_d${deg}_seed${seed}.csv"
        if [ -f "$out" ] && [ "$FORCE" != "1" ]; then
          skipped=$((skipped + 1))
          continue
        fi
        n=$((n + 1))
        echo "[$n] $prob $method d$deg s$seed  $(date +%H:%M:%S)"
        if ! python -m experiments.lp.run \
            --prob "$prob" --method "$method" --deg "$deg" --seed "$seed" \
            --save_dir "$SAVE_DIR"; then
          echo "[FAIL] $prob $method d$deg s$seed"
          FAILED="$FAILED ${prob}/${method}/d${deg}/s${seed}"
        fi
      done
    done
  done
done

echo "=== LP baselines done $(date +%H:%M:%S): $n trained, $skipped already present ==="
if [ -n "$FAILED" ]; then
  echo "=== failed:$FAILED ==="
  exit 1
fi

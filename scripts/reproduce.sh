#!/bin/bash
set -u
cd "$(dirname "$0")/.."

EXPERIMENTS="${EXPERIMENTS:-lp energy}"
rc=0

echo "########## CPR reproduction start $(date) ##########"
echo "  experiments=[$EXPERIMENTS]"
echo
echo "  Each experiment is also runnable on its own:"
echo "    bash scripts/reproduce_lp.sh"
echo "    bash scripts/reproduce_energy.sh"

for experiment in $EXPERIMENTS; do
  case "$experiment" in
    lp|energy) ;;
    *) echo "unknown experiment: $experiment (expected 'lp' or 'energy')" >&2
       exit 2;;
  esac
  echo
  echo "#################### $experiment ####################"
  bash "scripts/reproduce_$experiment.sh" || rc=1
done

echo
if [ "$rc" -eq 0 ]; then
  echo "########## CPR reproduction complete $(date) ##########"
else
  echo "########## CPR reproduction finished with failures $(date) ##########"
fi
exit "$rc"

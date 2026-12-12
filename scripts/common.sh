STATUS=""

stamp() { date +%H:%M:%S; }

banner() { echo; echo "==================== $* ($(stamp)) ===================="; }

record() { STATUS="$STATUS $1:$2"; }

count() { set -- $1; echo $#; }

has_stage() { case " $STAGES " in *" $1 "*) return 0;; *) return 1;; esac; }

run_stage() {
  local name="$1"; shift
  banner "$name"
  ( "$@" ) > "$LOGDIR/$name.log" 2>&1
  local rc=$?
  echo "  $name rc=$rc  -> $LOGDIR/$name.log"
  grep -aE "^\[FAIL\]|Traceback|Error" "$LOGDIR/$name.log" | head -10
  record "$name" "$rc"
  return $rc
}

check_environment() {
  banner "check: environment"
  python - <<'PY'
import importlib
import sys

missing = [m for m in ("torch", "numpy", "pandas", "scipy", "osqp",
                       "gurobipy", "matplotlib", "pyepo")
           if importlib.util.find_spec(m) is None]
if missing:
    sys.exit(f"missing packages: {', '.join(missing)}; see requirements.txt")

import gurobipy as gp
model = gp.Model()
model.dispose()
print("packages and Gurobi license OK")
PY
  local rc=$?
  record check "$rc"
  return $rc
}

check_energy_data() {
  local root="third_party/ltr-predopt/EnergyExperiment"
  local missing=0
  for name in prices2013.dat EnergyCost/load1/day01.txt EnergyCost/load2/day01.txt; do
    if [ ! -f "$root/$name" ]; then
      echo "  missing vendored energy data: $root/$name"
      missing=1
    fi
  done
  [ "$missing" -eq 0 ] && echo "vendored LTR-PredOpt data OK"
  record energy_data "$missing"
  return $missing
}

print_status() {
  banner "SUMMARY"
  local failed=0
  for entry in $STATUS; do
    local stage="${entry%%:*}" st="${entry##*:}" mark
    if [ "$st" = "0" ]; then mark="ok"; else mark="FAILED(rc=$st)"; failed=1; fi
    printf "  %-14s %s\n" "$stage" "$mark"
  done
  return $failed
}

count_figures() {
  local drawn=0 fig
  for fig in $1; do
    [ -f "figures/$fig.pdf" ] && drawn=$((drawn + 1))
  done
  echo "$drawn"
}

count_cells() {
  local template="$1" found=0 prob method deg seed path
  for prob in sp ks; do
    for method in $METHODS; do
      for deg in $DEGREES; do
        for seed in $SEEDS; do
          path="$template"
          path="${path//@prob/$prob}"
          path="${path//@method/$method}"
          path="${path//@deg/$deg}"
          path="${path//@seed/$seed}"
          [ -f "$path" ] && found=$((found + 1))
        done
      done
    done
  done
  echo "$found"
}

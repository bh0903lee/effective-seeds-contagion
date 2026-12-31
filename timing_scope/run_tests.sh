#!/usr/bin/env bash
# Tests of the trajectory mode, the graphs and the estimators of the timing-and-scope experiment. TEST_THREADS: default 4.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1
[ -x simulator/simulator ] || bash build.sh
"$PY" timing_scope/graphs.py
for t in test_cells test_trajectories test_estimators test_comparisons; do "$PY" "timing_scope/tests/$t.py"; done

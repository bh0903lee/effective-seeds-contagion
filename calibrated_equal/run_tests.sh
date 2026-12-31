#!/usr/bin/env bash
# Tests of the cell definitions of the calibrated-rules and equal-probability runs. TEST_THREADS: default 4.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1
[ -x simulator/simulator ] || bash build.sh
"$PY" calibrated_equal/tests/test_cells.py

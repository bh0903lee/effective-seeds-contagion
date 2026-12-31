#!/usr/bin/env bash
# bash calibrated_equal/run.sh STAGE [GROUP...]     STAGE: smoke (very few runs) or main; GROUP: E D (default: both, in this order)
# Finished cells are verified and skipped, so the command can be started again. Output: calibrated_equal/out/STAGE/.
# The analysis compares these runs with group M of the timing-and-scope experiment: run "bash timing_scope/run.sh main M" first.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
stage=${1:?usage: run.sh smoke|main [GROUP...]}
shift
[ $# -gt 0 ] || set -- E D
for group in "$@"; do
  "$PY" drive.py "$stage" "$group" --threads "${OMP_NUM_THREADS:-$(nproc)}"
done
"$PY" analyze.py "$stage"

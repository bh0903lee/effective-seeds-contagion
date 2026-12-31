#!/usr/bin/env bash
# bash timing_scope/run.sh STAGE [GROUP...]     STAGE: smoke (very few runs) or main; GROUP: M W K S G N (default: all, in this order)
# Finished cells are verified and skipped, so the command can be started again. Output: timing_scope/out/STAGE/.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
stage=${1:?usage: run.sh smoke|main [GROUP...]}
shift
[ $# -gt 0 ] || set -- M W K S G N
for group in "$@"; do
  "$PY" drive.py "$stage" "$group" --threads "${OMP_NUM_THREADS:-$(nproc)}"
done
"$PY" analyze.py "$stage"

#!/usr/bin/env bash
# bash ancestor_clusters/run.sh STAGE     STAGE: smoke (every call with very few runs, no analysis) or main
# main: finished outputs with the listed hash are not run again, so the command can be started again. smoke: every call is run again and no
# hash is compared. Output: ancestor_clusters/out/STAGE/.
# main: the analysis also needs groups M, S and G of timing_scope/ and group D of calibrated_equal/, which must have been run before, and
# six LOSS calls of the main experiment, which this script runs if they are missing (raw/). See README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
stage=${1:?usage: run.sh smoke|main}
"$PY" ancestor_clusters/run.py "$stage"
[ "$stage" = main ] || exit 0
for setting in base long slow; do "$PY" analysis/rerun.py main "$setting" extinction_time-LOSS --save raw; done
"$PY" ancestor_clusters/analyze.py
"$PY" ancestor_clusters/effective_seeds.py
"$PY" ancestor_clusters/calibration_error.py
"$PY" ancestor_clusters/equal_times.py
"$PY" ancestor_clusters/assumptions.py
"$PY" ancestor_clusters/figure_values.py

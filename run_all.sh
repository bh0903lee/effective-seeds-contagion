#!/usr/bin/env bash
# Repeat the main and the discount experiment from the first run to the results. See README.md for the time this takes.
# Verified simulator outputs are kept in raw/ and not run again when the script is started again. The script stops with exit code 1 if
# an output differs from the recorded hash (it is then in raw/different/) and with 2 if a simulator call failed.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
CXXFLAGS_EXTRA=${CXXFLAGS_EXTRA:--march=native} bash build.sh
"$PY" analysis/rerun.py all --save raw
"$PY" analysis/summarize.py raw new_data
"$PY" analysis/critical_points.py --raw raw --out new_data/main
DATA_DIR=new_data "$PY" analysis/cells.py
DATA_DIR=new_data "$PY" analysis/check_results.py --out new_results

#!/usr/bin/env bash
# bash equal_perimeter/run.sh STAGE     STAGE: test | smoke | main
# test   tests of the program shapes and of the analysis. SLOW=1 adds the statistical tests, which run several million contagions.
# smoke  the eight calls with 1/100 of the runs and other seeds, then the analysis. Output: equal_perimeter/out/smoke/.
# main   the calls C1-0.15 and C2-0.15-* of ancestor_clusters/, which give b(t) and S1(t), and the eight calls listed in
#        data/equal_perimeter/cells.csv, then the analysis. Finished outputs with the listed hash are not run again; the script stops
#        if an output differs. Output: equal_perimeter/out/main/, tables in its folder results/.
# OMP_NUM_THREADS sets the number of threads. See README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1
stage=${1:?usage: run.sh test|smoke|main}
[ -x equal_perimeter/shapes ] && [ -x ancestor_clusters/contact_process ] || bash build.sh
case "$stage" in
test)
    "$PY" equal_perimeter/tests/test_equal_perimeter.py
    if [ "${SLOW:-0}" = 1 ]; then "$PY" equal_perimeter/tests/test_statistics.py; fi
    ;;
smoke)
    "$PY" equal_perimeter/run.py smoke
    "$PY" equal_perimeter/analyze.py --stage smoke
    ;;
main)
    "$PY" ancestor_clusters/run.py main C1-0.15 C2-0.15-
    "$PY" equal_perimeter/run.py main
    "$PY" equal_perimeter/analyze.py --stage main
    ;;
*)
    echo "usage: run.sh test|smoke|main"; exit 2 ;;
esac

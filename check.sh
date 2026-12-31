#!/usr/bin/env bash
# Quick check: compile and test the simulator and the analysis, derive the simulator calls of the main and the discount experiment, rebuild
# their summaries from data/, check the index of numbers against these and the supplied results of the other simulations, test the cell
# definitions of calibrated_equal/, the programs of ancestor_clusters/ and equal_perimeter/ and the estimates of effective numbers of seeds, and repeat a few
# short original simulator calls (eight of the main and the discount experiment, three preliminary calls of group S of the timing-and-scope
# experiment, and four calls of ancestor_clusters/). It does not rerun the experiments, the resampling behind the stored standard errors, or
# the analysis of timing_scope/, calibrated_equal/, ancestor_clusters/ and equal_perimeter/; see README.md for those.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1
bash build.sh
"$PY" tests/test_simulator.py
"$PY" tests/test_analysis.py
"$PY" analysis/cells.py
"$PY" analysis/check_results.py
"$PY" analysis/rerun.py --sample
"$PY" timing_scope/check_cells.py --sample
"$PY" calibrated_equal/tests/test_cells.py
"$PY" ancestor_clusters/tests/test_ancestor_clusters.py
"$PY" ancestor_clusters/tests/test_effective_seeds.py
"$PY" ancestor_clusters/run.py check --sample
"$PY" equal_perimeter/tests/test_equal_perimeter.py
echo "quick check passed"

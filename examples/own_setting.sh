#!/usr/bin/env bash
# bash examples/own_setting.sh     The placement effect in a setting that is not in the paper: walks of 8 hops, recovery probability 0.3,
# FADE with f = 0.5, L = 96, 92 initially active sites, 2,000 runs of each start. Takes a few seconds.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
[ -x simulator/simulator ] || bash build.sh
mkdir -p output
simulator/simulator extinction L=96 k=92 ell=8 gamma=0.3 rule=0,0,0.5,0,0,0.02 runs=2000 steps=20000 seed=1 > output/own_setting.csv
"$PY" analysis/placement_effect.py output/own_setting.csv --step-limit 20000

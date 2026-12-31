#!/usr/bin/env bash
# Compile the simulator and the programs of ancestor_clusters/ and equal_perimeter/ (g++ with C++17 and OpenMP). CXXFLAGS_EXTRA=-march=native makes them faster;
# the output is the same, apart from the last digits of the extinction times of the contact process.
set -euo pipefail
cd "$(dirname "$0")"
${CXX:-g++} -O3 -std=c++17 -fopenmp -Wall ${CXXFLAGS_EXTRA:-} simulator/simulator.cpp -o simulator/simulator
for program in contact_process overlap contact_snapshot; do
  ${CXX:-g++} -O3 -std=c++17 -fopenmp -Wall ${CXXFLAGS_EXTRA:-} "ancestor_clusters/$program.cpp" -o "ancestor_clusters/$program"
done
${CXX:-g++} -O3 -std=c++17 -fopenmp -Wall ${CXXFLAGS_EXTRA:-} equal_perimeter/shapes.cpp -o equal_perimeter/shapes

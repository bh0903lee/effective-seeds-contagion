"""Runs the eight simulator calls of a stage: the dual sample, then the seven starts.

    python equal_perimeter/run.py main     outputs are kept in equal_perimeter/out/main/ and must have the SHA-256 listed in
                                           data/equal_perimeter/cells.csv. Stored outputs with the listed hash are not run again.
    python equal_perimeter/run.py smoke    1/100 of the runs with other seeds, in equal_perimeter/out/smoke/; always run again, and no
                                           hash is compared

OMP_NUM_THREADS sets the number of threads. Exit code: 0 all outputs as listed (smoke: all calls finished); 1 an output differs; 2 a call failed."""
import subprocess
import sys

import pandas as pd

import design
import geometry
from readers import output_hash


def main(stage):
    if stage not in design.STAGES:
        print(__doc__)
        return 2
    if not design.PROGRAM.exists():
        print("compile the programs first: bash build.sh")
        return 2
    geometry.write(design.COORDS)
    folder = design.OUTPUT / stage
    folder.mkdir(parents=True, exist_ok=True)
    listed = pd.read_csv(design.CELLS).set_index("cell").sha256 if stage == "main" else None
    different = 0
    for cell, a in design.calls(stage, folder).items():
        file = folder / f"{cell}.bin"
        if stage == "main" and file.exists() and output_hash(file) == listed[cell]:
            continue
        r = subprocess.run([str(design.PROGRAM), *(f"{k}={v}" for k, v in a.items())], stdout=subprocess.DEVNULL)
        if r.returncode:
            print("FAILED", cell)
            return 2
        if stage == "main" and output_hash(file) != listed[cell]:
            different += 1
            print("DIFFERENT", cell)
    print(f"{stage}: 8 calls, {different} outputs differ from the listed hash" if stage == "main" else "smoke: 8 calls finished")
    return int(different > 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) == 2 else ""))

"""The runs of this folder in one place: order of the starts, seeds, sizes and program arguments of the stages main and smoke.

python equal_perimeter/design.py     prints the eight calls of the stage main as listed in data/equal_perimeter/cells.csv

Output folder: equal_perimeter/out, or the folder named by EQUAL_PERIMETER_OUTPUT_DIR. The coordinate files of the starts are written
to its folder coords/ (geometry.py), the outputs of a stage to its folder main/ or smoke/."""
import functools
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import geometry  # noqa: E402
from geometry import ORDER  # noqa: E402

L = 640
LAMBDA = "1.40145450"  # 0.85 * 1.64877, the relative distance 0.15 below the critical point
BATCHES = 100
K = 256
DUAL = dict(dt=4, nt=24, select=2000)
DIRECT = dict(dt=2, cap=100000)
STAGES = dict(main=dict(offset=0, dual_runs=40_000_000, direct_runs=4_000_000),
              smoke=dict(offset=10000, dual_runs=400_000, direct_runs=40_000))  # the smoke run shares no random stream with the main run
OUTPUT = Path(os.environ.get("EQUAL_PERIMETER_OUTPUT_DIR", HERE / "out")).resolve()
COORDS = OUTPUT / "coords"
PROGRAM = HERE / "shapes"
CELLS = ROOT / "data" / "equal_perimeter" / "cells.csv"
M = (1 << 64) - 1


def dual_seed(stage):
    return 11001 + STAGES[stage]["offset"]


def direct_seed(stage, name):
    return 11101 + ORDER.index(name) + STAGES[stage]["offset"]


def seeds(stage):
    return {dual_seed(stage): STAGES[stage]["dual_runs"], **{direct_seed(stage, n): STAGES[stage]["direct_runs"] for n in ORDER}}


def dual_args(stage, folder):
    return dict(mode="dual", L=L, **{"lambda": LAMBDA}, runs=STAGES[stage]["dual_runs"], batches=BATCHES, seed=dual_seed(stage), **DUAL,
                starts=",".join(str(COORDS / f"{n}.txt") for n in ORDER), out=str(Path(folder) / "dual.bin"))


def direct_args(stage, name, folder):
    return dict(mode="direct", L=L, **{"lambda": LAMBDA}, runs=STAGES[stage]["direct_runs"], batches=BATCHES, seed=direct_seed(stage, name), **DIRECT,
                coords=str(COORDS / f"{name}.txt"), out=str(Path(folder) / f"direct_{name}.bin"))


def calls(stage, folder):
    """cell -> program arguments of the eight calls of a stage, the dual sample first."""
    return {"dual": dual_args(stage, folder), **{f"direct_{n}": direct_args(stage, n, folder) for n in ORDER}}


def listed(stage):
    """The calls as they are listed in data/equal_perimeter/cells.csv: without the output file, and with the names of the starts in
    place of their coordinate files."""
    out = {}
    for cell, a in calls(stage, ".").items():
        a = {k: v for k, v in a.items() if k != "out"}
        if "starts" in a:
            a["starts"] = ",".join(ORDER)
        else:
            a["coords"] = cell.split("_")[1]
        out[cell] = a
    return out


def site_hash(sites, L):
    """FNV-1a (64 bit) of L and of the sites x * L + y in their order; the same value is stored by shapes.cpp in its outputs."""
    h = 14695981039346656037
    for value, size in [(L, 8)] + [((x % L) * L + y % L, 4) for x, y in sites]:
        for byte in int(value).to_bytes(size, "little"):
            h = ((h ^ byte) * 1099511628211) & M
    return h


@functools.lru_cache(None)
def starts():
    """Coordinates and descriptions of the seven starts (geometry.checked)."""
    return geometry.checked()


def coords_hash(name):
    return site_hash(starts()[0][name], L)


if __name__ == "__main__":
    for cell, a in listed("main").items():
        print(cell, json.dumps(a))

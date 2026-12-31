"""Run calls of the timing-and-scope experiment again and compare the SHA-256 of the simulator output with data/timing_scope/cells.csv.

    python timing_scope/check_cells.py --sample            the three cheapest calls (preliminary scans of group S, a fraction of a second each)
    python timing_scope/check_cells.py W-base [LIST.csv]   every call whose name starts with this text; LIST.csv: another list (list_cells.py)

Exit code: 0 all identical; 1 at least one output differs; 2 the list is missing, nothing was selected, or a call failed."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

import graphs
from common import GRAPHS, ROOT, SIM, sha


def output_hash(args):
    args = dict(args)
    graph = args.pop("graph", None)
    if graph:
        if not (GRAPHS / f"{graph[0]}.json").exists():
            graphs.build(GRAPHS)
        if sha(GRAPHS / f"{graph[0]}.bin") != graph[1]:
            raise ValueError(f"graph file {graph[0]} differs from the one used in the paper")
        args["graph"] = GRAPHS / f"{graph[0]}.bin"
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "out.bin"
        subprocess.run([str(SIM), "trajectory", *(f"{k}={v}" for k, v in args.items()), f"out={out}"], check=True)
        return sha(out)


def main(selection, file=ROOT.parent / "data" / "timing_scope" / "cells.csv"):
    if not file.exists():
        print("missing:", file)
        return 2
    calls = pd.read_csv(file)
    calls = calls.nsmallest(3, "seconds") if selection == "--sample" else calls[calls.cell.str.startswith(selection)]
    if not len(calls):
        print("no call selected")
        return 2
    different = failed = 0
    for row in calls.itertuples():
        try:
            same = output_hash(json.loads(row.arguments)) == row.sha256
        except (subprocess.CalledProcessError, OSError, ValueError) as e:
            failed += 1
            print(row.cell, "FAILED", e, flush=True)
            continue
        different += not same
        print(row.cell, "identical" if same else "DIFFERENT", flush=True)
    print(f"{len(calls)} calls, {different} different, {failed} failed")
    return 2 if failed else int(different > 0)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], *map(Path, sys.argv[2:])))

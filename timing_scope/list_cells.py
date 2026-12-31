"""List the simulator calls of a finished stage with the SHA-256 of their outputs.

    python timing_scope/list_cells.py STAGE FILE.csv     STAGE: main or smoke; reads timing_scope/out/STAGE/raw

FILE.csv is replaced if it exists (only files inside data/ are refused): name a new file outside data/ and results/.

One row per call: cell, group, the arguments of the simulator mode `trajectory` as JSON (cap is the final step limit,
graph the name and SHA-256 of the graph file), seconds, and the SHA-256 of the binary simulator output. The store keeps the arrays of
that output as .npz; the output is rebuilt from them byte for byte. check_cells.py runs the listed calls again."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT, need, sha

LAYOUT = (("head", "<i8"), ("start", "<i8"), ("traj", "<i8"), ("T", "<i4"), ("inner", "<i4"), ("parts", "<i4"))


def output_hash(npz):
    h = hashlib.sha256()
    with np.load(npz) as z:
        for name, kind in LAYOUT:
            h.update(z[name].astype(kind).tobytes())
    return h.hexdigest()


def listing(raw, hash_of=output_hash):
    rows = []
    for m in sorted(Path(raw).glob("*/*.json")):
        d, npz = json.loads(m.read_text()), m.with_suffix(".npz")
        need(npz.exists() and sha(npz) == d["sha256"], "altered or missing arrays", npz)
        rows.append(dict(cell=m.stem, group=m.parent.name, arguments=json.dumps(dict(d["args"], cap=d["cap_used"])), seconds=d["seconds"], sha256=hash_of(npz)))
    need(rows, "no simulator calls in", raw)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    file = Path(sys.argv[2])
    need(not file.resolve().is_relative_to(ROOT.parent / "data"), "choose a file outside data/")
    listing(ROOT / "out" / sys.argv[1] / "raw").to_csv(file, index=False)

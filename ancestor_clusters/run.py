"""Runs the simulator calls listed in data/ancestor_clusters/cells.csv.

    python ancestor_clusters/run.py main [PREFIX ...]     calls whose name starts with one of the texts (default: all); outputs are kept in
                                                          ancestor_clusters/out/main/ and must have the listed SHA-256. Stored outputs are
                                                          verified and not run again.
    python ancestor_clusters/run.py smoke [PREFIX ...]    the same calls with very few runs, in ancestor_clusters/out/smoke/; always run
                                                          again, and no hash is compared
    python ancestor_clusters/run.py check PREFIX ...      repeats the calls and compares the SHA-256 without keeping the outputs
    python ancestor_clusters/run.py check --sample        the same for four short calls, one of every kind

OMP_NUM_THREADS sets the number of threads. Exit code: 0 all outputs as listed (smoke: all calls finished); 1 an output differs (main and check); 2 a call failed or none was selected."""
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from common import OUTPUT, arguments, call, cells, output_hash, sha256

SAMPLE = ["P2-match-base-XOR-20", "C2-0.15-20", "K1-cp-0.3-1", "K1-fixed-base-OR-1"]


def same(cell, file, shapes):
    row = cells().loc[cell]
    return file.exists() and output_hash(file) == row.sha256 and (not row.shapes_sha256 or shapes.exists() and sha256(shapes) == row.shapes_sha256)


def main(stage, selection):
    names = SAMPLE if selection == ["--sample"] else [c for c in cells().index if not selection or c.startswith(tuple(selection))]
    if stage not in ("main", "smoke", "check") or not names or (stage == "check" and not selection):
        print(__doc__)
        return 2
    different = failed = 0
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary) if stage == "check" else OUTPUT / stage
        folder.mkdir(parents=True, exist_ok=True)
        for c in names:
            file, shapes, start = folder / f"{c}.bin", folder / f"{c}.shapes", time.time()
            if stage == "main" and same(c, file, shapes):
                continue
            single = arguments(c).get("k", 1) == 1
            changes = dict(runs=2000 if single else 100) if stage == "smoke" else {}
            try:
                call(c, file, shapes, **changes)
            except (subprocess.CalledProcessError, OSError, ValueError) as e:
                failed += 1
                print(c, "FAILED", e, flush=True)
                continue
            ok = stage == "smoke" or same(c, file, shapes)
            different += not ok
            print(c, "finished" if stage == "smoke" else "identical" if ok else "DIFFERENT", f"({time.time() - start:.1f} s)", flush=True)
            if stage == "check":
                file.unlink()
    print(f"{len(names)} calls, {different} different, {failed} failed")
    return 2 if failed else int(different > 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "", sys.argv[2:]))

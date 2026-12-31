"""Shared by the tests of this folder: programs, a temporary folder with the coordinate files, and the report of a check."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "equal_perimeter"))
import geometry as G  # noqa: E402

SHAPES = ROOT / "equal_perimeter" / "shapes"
CONTACT = ROOT / "ancestor_clusters" / "contact_process"
LAM = "1.40145450"
THREADS = os.environ.get("OMP_NUM_THREADS", str(os.cpu_count()))
_folder = tempfile.TemporaryDirectory()
TMP = Path(_folder.name)
COORDS = TMP / "coords"
failed = []


def prepare():
    for program in (SHAPES, CONTACT):
        if not program.exists():
            sys.exit("compile the programs first: bash build.sh")
    return G.write(COORDS)


def report(name, ok, text):
    print(("PASS" if ok else "FAIL"), name, "|", text, flush=True)
    if not ok:
        failed.append(name)


def call(program, threads=THREADS, expect_fail=None, **a):
    """Runs a program. expect_fail: text that must be in the error message of a run that must fail with exit code 3."""
    r = subprocess.run([str(program), *(f"{k}={v}" for k, v in a.items())], capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS=str(threads)))
    if expect_fail is not None:
        return r.returncode == 3 and expect_fail in r.stderr
    if r.returncode:
        raise RuntimeError(f"{program} {a}: {r.stderr}")
    return r.stdout


def sites_file(name, sites):
    f = TMP / name
    f.write_text("".join(f"{x} {y}\n" for x, y in sites))
    return f


def batch_se(x, runs):
    """Mean over runs and its standard error from per-batch sums x [batches, ...]."""
    m = x / (runs / len(x))
    return m.mean(0), m.std(0, ddof=1) / np.sqrt(len(x))


def run(tests):
    """Runs the test functions; a test that raises an error has failed. Returns the exit code."""
    prepare()
    bad = []
    for test in tests:
        before = len(failed)
        try:
            test()
        except Exception as e:
            report(test.__name__, False, f"error: {e!r}")
        if len(failed) > before:
            bad.append(test.__name__)
    print(f"{len(tests) - len(bad)} of {len(tests)} test functions passed" + (f"; FAILED: {bad} (checks: {failed})" if bad else ""))
    return 1 if bad else 0

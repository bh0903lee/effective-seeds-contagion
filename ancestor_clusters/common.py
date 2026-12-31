"""The list of simulator calls, the programs, and readers of their binary outputs.

data/ancestor_clusters/cells.csv holds one row per call: cell, group, program, arguments (JSON, passed as key=value), seconds, sha256 (of the
whole binary output except the float64 extinction times at the end of a contact-process output, see output_hash) and shapes_sha256 (of the
file of cluster shapes, where the call writes one)."""
import functools
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CELLS = ROOT / "data" / "ancestor_clusters" / "cells.csv"
OUTPUT = Path(os.environ.get("ANCESTOR_OUTPUT_DIR", HERE / "out"))
PROGRAMS = {"trajectory": [ROOT / "simulator" / "simulator", "trajectory"], "dual": [ROOT / "simulator" / "simulator", "dual"], "contact_process": [HERE / "contact_process"]}
OVERLAP, SNAPSHOT = HERE / "overlap", HERE / "contact_snapshot"
LAMBDA_C = 1.64877  # critical point of the contact process
MU_T = (1, 1.5, 2, 3, 4, 5, 6)  # times, in units of 1/mu, at which the shapes of ancestor clusters are stored
SETTINGS = ("base", "long", "slow")
RULES = ("OR", "XOR", "COIN", "FADE", "FADEd", "COINd", "COINt")


def need(ok, *why):
    if not ok:
        raise ValueError(" ".join(map(str, why)))


@functools.lru_cache(None)
def cells():
    d = pd.read_csv(CELLS, keep_default_na=False).set_index("cell", drop=False)
    need(not d.index.duplicated().any(), "duplicate cells")
    return d


@functools.lru_cache(None)
def arguments(cell):
    return json.loads(cells().arguments[cell])


def call(cell, out, shapes=None, **changes):
    """Run one simulator call and write its output to out (and the cluster shapes to shapes)."""
    row = cells().loc[cell]
    program = PROGRAMS[row.program]
    need(program[0].exists(), "compile the programs first: bash build.sh")
    a = dict(arguments(cell), **changes, out=out)
    if row.shapes_sha256:
        a["shapes"] = shapes or f"{out}.shapes"
    subprocess.run([*map(str, program), *(f"{k}={v}" for k, v in a.items())], check=True)


def output_hash(file):
    """SHA-256 of an output without the float64 block at the end of a contact-process output. These extinction times are floating-point
    numbers, whose last digits may depend on the compiler, and (for their sums) on the number of threads. Other outputs are hashed whole."""
    b = Path(file).read_bytes()
    if np.frombuffer(b, "<i8", 1)[0] == 40711:
        batches, runs = np.frombuffer(b, "<i8", 3)[1:]
        b = b[: len(b) - 8 * int(runs if runs <= 1 << 20 else 2 * batches)]
    return hashlib.sha256(b).hexdigest()


def sha256(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def output(cell):
    f = OUTPUT / "main" / f"{cell}.bin"
    need(f.exists(), "missing output, run ancestor_clusters/run.py first:", f)
    return f


def shapes(cell):
    f = OUTPUT / "main" / f"{cell}.shapes"
    need(f.exists(), "missing output, run ancestor_clusters/run.py first:", f)
    return f


def read_contact(f):
    """alive, n: runs with activity and sums of active sites [batches, times]; T: extinction time of every run, or sums of T and T^2 per batch."""
    b = Path(f).read_bytes()
    head = np.frombuffer(b, "<i8", 8)
    need(head[0] == 40711, "not an output of contact_process:", f)
    batches, runs, length, _, _, nt, bins = map(int, head[1:])
    o = 64
    times = np.frombuffer(b, "<i8", nt, o)
    o += times.nbytes
    histogram = np.frombuffer(b, "<i8", batches * nt * bins, o).reshape(batches, nt, bins)
    o += histogram.nbytes
    x = np.frombuffer(b, "<i8", batches * 2 * length, o).reshape(batches, 2, length)
    last = np.frombuffer(b, "<f8", offset=o + x.nbytes)
    keep = runs <= 1 << 20
    need(len(last) == (runs if keep else 2 * batches), "size of", f)
    return dict(runs=runs, batches=batches, alive=x[:, 0], n=x[:, 1], times=times, histogram=histogram, **({"T": last} if keep else {"sums": last.reshape(batches, 2)}))


def read_dual(f):
    """alive, n: runs with a nonempty dual set and sums of its size [batches, steps]; histogram of the size at the listed times."""
    b = np.fromfile(f, "<i8")
    need(b[0] == 40712, "not an output of mode dual:", f)
    batches, runs, length, nt, bins = map(int, b[1:6])
    times, o = b[6 : 6 + nt], 6 + nt
    x = b[o : o + batches * 2 * length].reshape(batches, 2, length)
    histogram = b[o + x.size :]
    need(len(histogram) == batches * nt * bins, "size of", f)
    return dict(runs=runs, batches=batches, alive=x[:, 0], n=x[:, 1], times=times, histogram=histogram.reshape(batches, nt, bins))


def read_trajectory(f):
    """n, alive: sums of active sites and runs with activity [batches, start, steps]; start 0 clustered, 1 random (or single or full)."""
    b = Path(f).read_bytes()
    head = np.frombuffer(b, "<i8", 8)
    need(head[0] == 40511, "not an output of mode trajectory:", f)
    batches, runs, _, length, fields, _, _ = map(int, head[1:])
    o = 64 + batches * 48
    x = np.frombuffer(b, "<i8", batches * 2 * fields * length, o).reshape(batches, 2, fields, length)
    o += x.nbytes
    d = dict(runs=runs, batches=batches, n=x[:, :, 0], alive=x[:, :, 1])
    if len(b) - o == runs * 24:
        d["T"] = np.frombuffer(b, "<i4", runs * 2, o).reshape(runs, 2)
    else:
        need(len(b) - o == batches * 32, "size of", f)
        d["sums"] = np.frombuffer(b, "<i8", batches * 4, o).reshape(batches, 2, 2)
    return d


def overlap(shape_file, L, k, M, degree, seed, most):
    """Seven numbers printed by overlap.cpp for M clusters of k/M sites (M = k: random sites)."""
    out = subprocess.run([str(OVERLAP), str(shape_file), *map(str, (L, k, M, degree, seed, most))], capture_output=True, text=True, check=True).stdout
    return [float(x) for x in out.split()]


def overlaps(shape_file, L, k, M, degree, seed, most):
    """H of every shape, for the same starts as in overlap()."""
    out = subprocess.run([str(OVERLAP), str(shape_file), *map(str, (L, k, M, degree, seed, most)), "each"], capture_output=True, text=True, check=True).stdout
    return np.array(out.split(), float)


def overlaps_of_starts(shape_file, L, k, M, degree, seed, most, starts):
    """Mean H of each of the starts over the first and the second half of the shapes [starts, 2]; all starts meet the same shapes."""
    out = subprocess.run([str(OVERLAP), str(shape_file), *map(str, (L, k, M, degree, seed, most)), "starts", str(starts)], capture_output=True, text=True, check=True).stdout
    return np.array(out.split(), float).reshape(starts, 2)

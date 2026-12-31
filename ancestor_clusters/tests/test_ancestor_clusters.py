"""python ancestor_clusters/tests/test_ancestor_clusters.py   Tests of the dual process, the contact process, the geometric factor and the list of
calls, with small simulator calls of their own (TEST_THREADS, default 4; about half a minute)."""
import itertools
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

if not __debug__:
    sys.exit("run the tests without -O")
os.environ["OMP_NUM_THREADS"] = os.environ.get("TEST_THREADS", "4")
SIMULATOR = str(C.ROOT / "simulator" / "simulator")


def run(*command, ok=True):
    p = subprocess.run(list(map(str, command)), capture_output=True, text=True)
    assert (p.returncode == 0) == ok, (command, p.stderr)
    return p.stdout


def z(a, b):
    """z of two batch-wise estimates."""
    return (a.mean(0) - b.mean(0)) / np.maximum(np.hypot(a.std(0, ddof=1), b.std(0, ddof=1)) / 10, 1e-12)


def write_shapes(file, shapes):
    np.concatenate([np.r_[len(s), np.ravel(s)] for s in shapes]).astype("<i4").tofile(file)


with tempfile.TemporaryDirectory() as t:
    # duality: the survival of the dual set equals the density of the fully active start, its mean size the mean number from one site
    for rule in ("0,0,0,0,0,0.04", "0,0.06,0,0,0,0.045"):
        w = [f"rule={rule}", "ell=6", "gamma=0.4", "batches=100", f"out={t}/a"]
        run(SIMULATOR, "dual", "L=40", "runs=200000", "seed=1", "times=5,20", *w)
        d = C.read_dual(f"{t}/a")
        run(SIMULATOR, "trajectory", "L=40", "k=1600", "arms=1", "tables=0", "runs=4000", "seed=2", *w)
        full = C.read_trajectory(f"{t}/a")
        run(SIMULATOR, "trajectory", "L=40", "k=1", "arms=1", "tables=0", "runs=200000", "seed=3", *w)
        one = C.read_trajectory(f"{t}/a")
        s = slice(1, 40, 4)
        assert np.abs(z(d["alive"][:, s] / 2000, full["n"][:, 1, s] / 40 / 1600)).max() < 4.5, rule
        assert np.abs(z(d["n"][:, s] / 2000, one["n"][:, 1, s] / 2000)).max() < 4.5, rule
        assert (d["histogram"].sum(2) == d["alive"][:, d["times"]]).all() and (d["histogram"] @ np.arange(4096) == d["n"][:, d["times"]]).all()
    for bad in ("1,0,0,0,0,0.04", "0,0,0.5,0,0,0.04"):
        run(SIMULATOR, "dual", "L=40", "runs=100", f"rule={bad}", "times=5", f"out={t}/a", ok=False)
    print("dual process: survival and size agree with the forward process")

    # per-batch sums of T and T^2 equal those of the table of extinction times; full start
    call = [SIMULATOR, "trajectory", "L=20", "k=400", "arms=1", "runs=1000", "seed=4", "rule=0,0,0,0,0,0.04", f"out={t}/a"]
    run(*call)
    T = C.read_trajectory(f"{t}/a")["T"][:, 1].astype(np.int64)
    run(*call, "tables=0")
    sums = C.read_trajectory(f"{t}/a")["sums"][:, 1]
    assert all((sums[:, p - 1] == np.bincount(np.arange(1000) % 100, T**p, 100)).all() for p in (1, 2))
    print("sums of the extinction times agree with the table")

    # contact process without transmission: independent sites that recover at rate 1; self-duality with transmission
    contact = [HERE / "contact_process", "batches=100", "cap=200000", f"out={t}/a"]
    run(*contact, "L=20", "k=50", "start=random", "lambda=0", "runs=20000", "seed=5", "dt=0.5")
    d = C.read_contact(f"{t}/a")
    p = np.exp(-0.5 * np.arange(1, 8))
    assert np.abs(d["n"][:, 1:8].sum(0) / 1e6 - p).max() < 4.5 * 0.5e-3
    assert abs(d["T"].mean() - sum(1 / i for i in range(1, 51))) < 4.5 * d["T"].std() / 20000**0.5
    run(*contact, "L=30", "k=1", "start=random", "lambda=1.2", "runs=200000", "seed=6", "dt=0.5", "times=8", f"shapes={t}/s")
    one, records = C.read_contact(f"{t}/a"), np.fromfile(f"{t}/s", "<i4")
    run(*contact, "L=30", "k=900", "start=full", "lambda=1.2", "runs=4000", "seed=7", "dt=0.5")
    full = C.read_contact(f"{t}/a")
    assert np.abs(z(one["alive"][:, 1:12] / 2000, full["n"][:, 1:12] / 40 / 900)).max() < 4.5
    assert len(records) == one["alive"][:, 8].sum() + 2 * one["n"][:, 8].sum()
    print("contact process: recovery, self-duality and shapes")

    # geometric factor: single sites, and a pair against the direct count over all translations
    write_shapes(f"{t}/s", [[(0, 0)]] * 20)
    for M in (1, 4, 64):
        out = C.overlap(f"{t}/s", 40, 64, M, 8, 1, 20)
        assert out[:3] == [20, 64, 0] and out[5] == 1
    write_shapes(f"{t}/s", [[(0, 0), (3, -1)]] * 20000)
    H = C.overlap(f"{t}/s", 11, 2, 2, 4, 1, 20000)
    each = C.overlaps(f"{t}/s", 11, 2, 2, 4, 1, 20000)
    assert len(each) == 20000 and abs(each.mean() - H[1]) < 1e-6 * H[1]
    site = [(x, y) for x in range(11) for y in range(11)]
    counts = [len({((a[0] - k[0]) % 11, (a[1] - k[1]) % 11) for a in pair for k in ((0, 0), (3, -1))}) for pair in itertools.combinations(site, 2)]
    assert abs(H[1] - np.mean(counts)) < 4.5 * max(H[2], 1e-3), (H, np.mean(counts))
    # the same starts against all shapes: for a compact start of two sites and the shape above, both halves of the shapes give the direct count
    pair = C.overlaps_of_starts(f"{t}/s", 11, 2, 1, 4, 1, 100, 50)
    direct = {len({((a[0] - k[0]) % 11, (a[1] - k[1]) % 11) for a in ((0, 0), step) for k in ((0, 0), (3, -1))}) for step in ((0, 1), (1, 0))}
    assert pair.shape == (50, 2) and (pair[:, 0] == pair[:, 1]).all() and set(pair[:, 0]) <= direct
    print("geometric factor agrees with direct counts")

# the list of calls: adoption probabilities from config/matched_rates.csv, rates of the contact process, seeds
rates = pd.read_csv(C.ROOT / "config" / "matched_rates.csv").set_index(["setting", "rule", "L"]).beta
names = dict(FADEd="FADE_delta", COINd="COIN_delta", COINt="COIN_tot")
seeds = set()
M = pd.read_csv(C.ROOT / "data" / "timing_scope" / "cells.csv").set_index("cell").arguments
matched_loss = {s: pd.read_csv(C.ROOT / "data" / "main" / s / "cells.csv").set_index("cell").beta for s in C.SETTINGS}
last = lambda rule: float(rule.split(",")[-1])
for row in C.cells().itertuples():
    a = json.loads(row.arguments)
    assert a["runs"] % a["batches"] == 0 and a["seed"] not in seeds, row.cell
    seeds.add(a["seed"])
    assert a["runs"] <= {"dual": 2_000_000_000, "trajectory": 500_000_000}.get(row.program, 10**12), row.cell
    if row.group == "K4":  # the dual sets of Fig. 6(a) use the adoption probability of the measured OR cell
        assert last(a["rule"]) == last(json.loads(M["M-base-160-OR"])["rule"]), row.cell
    part = row.cell.split("-")
    if "lambda" in a:
        e = float(part[2] if part[1] == "cp" else part[1])
        assert abs(float(a["lambda"]) - C.LAMBDA_C * (1 - e)) < 1e-8, row.cell
    elif part[1] in ("match", "match160") and part[3] == "LOSS":
        assert abs(last(a["rule"]) - matched_loss[part[2]][f"extinction_time-LOSS-{160 if part[1] == 'match160' else 320}"]) < 1e-8, row.cell
    elif part[1] in ("match", "match160"):
        assert abs(float(a["rule"].split(",")[-1]) - rates[part[2], names.get(part[3], part[3]), 160 if part[1] == "match160" else 320]) < 1e-8, row.cell
times = pd.read_csv(C.ROOT / "data" / "ancestor_clusters" / "equal_times.csv")
for x in times.itertuples():  # the dual sets were sampled at the listed time, and the clustered runs have the listed start
    name = f"{dict(cp='cp-0.15', OR='fixed-base-OR')[x.model]}-{x.k}"
    parts = [c for c in C.cells().index if c == f"T4-{name}-{x.u}" or c.startswith(f"T4-{name}-{x.u}-part")]
    assert parts and all(int(C.arguments(c)["times"]) == x.time_index for c in parts), name
    a = C.arguments(f"T3-{name}")
    assert (a["L"], a["k"]) == (x.L, x.k) and abs(x.time_index * float(a.get("dt", 1)) - x.t) < 1e-6, name
print(f"{len(seeds)} calls: parameters and seeds as described")

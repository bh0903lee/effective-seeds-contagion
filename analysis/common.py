"""Paths, configuration, contamination rules, simulator calls and data files shared by the analysis scripts."""
import functools
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SIMULATOR = ROOT / "simulator" / "simulator"
CONFIG = json.loads((ROOT / "config" / "experiments.json").read_text())
RESULTS = ROOT / "results"
SETTINGS = ["base", "long", "slow"]
EXPERIMENTS = ["main", "discount"]
SIZES = [160, 320]
MAIN_RULES = CONFIG["main"]["rules"]
DISCOUNT_RULES = CONFIG["discount"]["rules"]
COLUMNS = ["cell", "mode", "L", "rule", "parameter", "beta", "k", "runs", "steps", "seed"]


def need(ok, *why):
    if not ok:
        raise ValueError(" ".join(map(str, why)))


def data_dir():
    """Folder of the run summaries: data/, or the folder named by DATA_DIR (for summaries of your own runs)."""
    return Path(os.environ.get("DATA_DIR", ROOT / "data"))


def new_output(folder, *inputs):
    """The folder as an absolute path, refused if it lies in the distributed data/ or results/ or in one of the given input folders:
    scripts that write summaries never overwrite the distributed files or their own input."""
    folder = Path(folder).resolve()
    for kept in (ROOT / "data", RESULTS, *inputs):
        need(not folder.is_relative_to(kept.resolve()), "choose an output folder outside", kept)
    return folder


def walk(setting):
    s = CONFIG["settings"][setting]
    return s["ell"], s["gamma"]


def initial_sites(L):
    return max(16, L * L // 100)


def weights(rule, parameter, ell):
    """Contamination probability after n = 1..ell active departures (all rules but LOSS)."""
    n = np.arange(ell)
    kind = rule.split("_")[0]
    if kind == "OR":
        return np.ones(ell)
    if kind == "XOR":
        return (n % 2 == 0).astype(float)
    if kind == "FADE":
        return (1 - parameter) ** n
    need(kind == "COIN", "no contamination weights for", rule)
    return np.r_[1.0, np.full(ell - 1, parameter)]


def rule_text(rule, parameter, beta):
    """Rule argument of the simulator: q,c,f,h,perm,beta."""
    kind, p = rule.split("_")[0], f"{float(parameter)!r}"
    if kind == "COIN" and float(parameter) == 0:
        kind, p = "FADE", "1.0"  # never contaminated after a second active departure
    elif kind in ("FADE", "LOSS") and float(parameter) == 0:
        kind = "OR"
    options = {"OR": "0,0,0,0,0", "XOR": "1,0,0,0,0", "COIN": f"0,0,0,{p},0", "FADE": f"0,0,{p},0,0", "LOSS": f"0,{p},0,0,0"}
    return f"{options[kind]},{float(beta)!r}"


def simulate(setting, row):
    """Output of one simulator call, as bytes (CSV). row has the columns of cells.csv."""
    need(SIMULATOR.exists(), "build the simulator first: bash build.sh")
    ell, gamma = walk(setting)
    call = [str(SIMULATOR), row["mode"], f"L={row['L']}", f"rule={rule_text(row['rule'], row['parameter'], row['beta'])}",
            f"runs={row['runs']}", f"steps={row['steps']}", f"seed={row['seed']}", f"ell={ell}", f"gamma={gamma}"]
    if row["mode"] in ("extinction", "arrivals", "snapshot"):
        call.append(f"k={row['k']}")
    return subprocess.run(call, capture_output=True, check=True).stdout


def sha256(b):
    return hashlib.sha256(b).hexdigest()


@functools.lru_cache(None)
def cells(experiment, setting):
    """List of the simulator calls, indexed by cell name."""
    return pd.read_csv(data_dir() / experiment / setting / "cells.csv", float_precision="round_trip").set_index("cell", drop=False)


@functools.lru_cache(None)
def _times(experiment, setting):
    d = pd.read_csv(data_dir() / experiment / setting / "extinction_times.csv.gz")
    return {c: g[["T", "C", "R"]].values for c, g in d.groupby("cell", sort=False)}


def histogram_moments(times, counts):
    """Moments of integer times, exact up to the final division. counts: number of runs that ended at each time."""
    t, n = [int(x) for x in times], [int(x) for x in counts]
    runs, s1, s2 = sum(n), sum(a * b for a, b in zip(t, n)), sum(a * a * b for a, b in zip(t, n))
    need(runs >= 2 and min(n) >= 0, "at least two runs of each start are needed")
    variance = (runs * s2 - s1 * s1) / (runs * (runs - 1))
    return dict(runs=runs, mean=s1 / runs, se=(variance / runs) ** 0.5, longest=max(a for a, b in zip(t, n) if b))


def moments(experiment, setting, cell):
    """Number of runs, mean, standard error and largest value of the extinction time for each start."""
    h = _times(experiment, setting)[cell]
    return {start: histogram_moments(h[:, 0], h[:, column]) for start, column in (("C", 1), ("R", 2))}


def restricted_mean(experiment, setting, cell, steps):
    """Mean of min(T, steps) for the random start."""
    h = _times(experiment, setting)[cell]
    return int((np.minimum(h[:, 0], steps) * h[:, 2]).sum()) / int(h[:, 2].sum())


@functools.lru_cache(None)
def arrival_runs(experiment, setting):
    return pd.read_csv(data_dir() / experiment / setting / "arrivals.csv.gz")


def arrivals(experiment, setting, cell):
    """First-step arrivals at inactive sites per run (rows) by number of active departures 0..ell (columns), for each start."""
    d = arrival_runs(experiment, setting)
    d = d[d.cell == cell].sort_values("run")
    ell = walk(setting)[0]
    v = d[[f"n{j}" for j in range(ell + 1)]].values
    return {"C": v[d.run.values % 2 == 0], "R": v[d.run.values % 2 == 1]}


@functools.lru_cache(None)
def calibration_counts(setting):
    """Arrivals by number of active departures in the calibration runs of FADE, pooled over the runs."""
    return pd.read_csv(data_dir() / "main" / setting / "fade_calibration.csv").set_index("departures").arrivals


def save(summaries, folder):
    """Write each summary as CSV with ten significant digits. The distributed results are never overwritten."""
    folder = new_output(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in summaries.items():
        pd.DataFrame(rows).to_csv(folder / f"{name}.csv", index=False, float_format="%.10g")

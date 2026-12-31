"""Placement effect of your own runs.

    python analysis/placement_effect.py FILE.csv [--level 0.95] [--step-limit N]

FILE.csv has one row per run and two columns (others are ignored):
    start   C for the clustered start, R for the random start (the simulator's column name `arm` is accepted too)
    T       extinction time, a positive number
The runs must be independent; the numbers of runs from C and R may differ. Some hundred runs of each start are needed for the normal
approximation. The precision depends on the spread of T within each start and on both numbers of runs.

--step-limit N: largest number of steps that was simulated. A run with T > N was still active (the simulator writes N + 1); the mean
extinction time is then unknown and the script stops. Simulate longer instead of leaving such runs out. Always give it for output of
the simulator mode extinction: without it N + 1 is counted as an extinction time.

Prints y = 1 - mean(T_C)/mean(T_R), its delta-method standard error, and an interval that is symmetric in log(mean(T_C)/mean(T_R)).
The interval holds for this one effect; it contains no matching allowance and no correction for several comparisons."""
import argparse
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

import estimators as E
from common import need


def sample_moments(times):
    t = np.asarray(times, float)
    need(len(t) >= 2, "at least two runs of each start are needed")
    need(np.isfinite(t).all() and (t > 0).all(), "extinction times must be positive, finite numbers")
    return dict(runs=len(t), mean=float(t.mean()), se=float(t.std(ddof=1) / len(t) ** 0.5), longest=float(t.max()))


def placement_effect(clustered, random, level=0.95, step_limit=None):
    """clustered, random: extinction times of independent runs from C and R."""
    need(0 < level < 1, "the level must lie between 0 and 1")
    c, r = sample_moments(clustered), sample_moments(random)
    if step_limit is not None:
        active = int((np.asarray(clustered) > step_limit).sum() + (np.asarray(random) > step_limit).sum())
        need(active == 0, active, "runs were still active at step", step_limit)
    e = E.placement_effect(c, r)
    half = norm.ppf(0.5 + level / 2) * e["se"] / (1 - e["y"])
    return dict(y=e["y"], standard_error=e["se"], low=1 - (1 - e["y"]) * np.exp(half), high=1 - (1 - e["y"]) * np.exp(-half), level=level,
                runs_C=c["runs"], runs_R=r["runs"], mean_T_C=c["mean"], mean_T_R=r["mean"])


def read(file):
    d = pd.read_csv(file)
    if "start" not in d and "arm" in d:
        d = d.rename(columns={"arm": "start"})
    need({"start", "T"} <= set(d.columns), "the file needs the columns start and T")
    need(set(d.start) == {"C", "R"}, "start must be C or R, and both must occur")
    return d["T"][d.start == "C"].values, d["T"][d.start == "R"].values


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file")
    p.add_argument("--level", type=float, default=0.95)
    p.add_argument("--step-limit", type=float)
    a = p.parse_args()
    try:
        result = placement_effect(*read(a.file), a.level, a.step_limit)
    except ValueError as e:
        sys.exit(f"error: {e}")
    for k, v in result.items():
        print(f"{k:15s} {v:.6g}")

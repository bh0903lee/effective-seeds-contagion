"""Condense saved simulator output (rerun.py --save) into the files of data/.

    python analysis/summarize.py raw my_data

Reads raw/<experiment>/<setting>/<cell>.csv.gz and writes my_data/<experiment>/<setting>/:
    extinction_times.csv.gz    how many runs of each start ended at step T
    critical_decay.csv.gz      active sites summed over min(runs, 100) batches; run i belongs to batch i % batches
    critical_spreading.csv.gz  the same for spreading runs
    arrivals.csv.gz            first-step arrivals of every run by number of active departures
    fade_calibration.csv       arrivals pooled over the calibration runs
cells.csv, the list of calls, is copied. The target may not lie in data/ or results/ of the repository. The analysis also needs critical_point_errors.csv, which critical_points.py --raw computes.
This script is for complete reruns of the calls listed in data/; for a single file of your own runs see placement_effect.py."""
import io
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import EXPERIMENTS, SETTINGS, cells, data_dir, need, new_output

BATCHES = 100


def extinction(name, d):
    n = np.bincount(d["T"].values[d.arm.values == "C"]), np.bincount(d["T"].values[d.arm.values == "R"])
    size = max(map(len, n))
    c, r = (np.pad(x, (0, size - len(x))) for x in n)
    t = np.flatnonzero(c + r)
    return pd.DataFrame(dict(cell=name, T=t, C=c[t], R=r[t]))


def critical(name, d, runs):
    v = d.pivot(index="run", columns="t", values="n")
    count = min(runs, BATCHES)
    sums = v.groupby(v.index.values % count).sum()
    out = pd.DataFrame(sums.values.T.astype(np.int64), columns=[f"b{i}" for i in range(count)])
    out.insert(0, "runs", runs)
    out.insert(0, "t", v.columns.values)
    out.insert(0, "cell", name)
    return out


def arrival_table(name, d):
    v = d.pivot(index="run", columns="j", values="n").astype(np.int64)
    v.columns = [f"n{j}" for j in v.columns]
    v = v.reset_index()
    v.insert(0, "cell", name)
    return v


def save(parts, file):
    d = pd.concat(parts, ignore_index=True)
    for c in d.columns:
        if d[c].dtype == float:
            d[c] = d[c].astype("Int64")
    d.to_csv(file, index=False, compression=dict(method="gzip", compresslevel=9, mtime=0) if str(file).endswith(".gz") else None)


def summarize(experiment, setting, read, folder):
    """read(row) returns the simulator output of one call as a data frame."""
    folder = Path(folder) / experiment / setting
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, row in cells(experiment, setting).iterrows():
        d = read(row)
        need(d.notna().all().all(), "missing values in", name)
        if row["mode"] == "extinction":
            out.setdefault("extinction_times.csv.gz", []).append(extinction(name, d))
        elif row["mode"] in ("decay", "spreading"):
            out.setdefault(f"critical_{row['mode']}.csv.gz", []).append(critical(name, d, row.runs))
        elif name == "fade_calibration":
            n = d.groupby("j").n.sum()
            out["fade_calibration.csv"] = [pd.DataFrame(dict(departures=n.index, arrivals=n.values.astype(np.int64)))]
        else:
            out.setdefault("arrivals.csv.gz", []).append(arrival_table(name, d))
    for name, parts in out.items():
        save(parts, folder / name)


def main(raw, target):
    target = new_output(target, data_dir())
    for experiment in EXPERIMENTS:
        for setting in SETTINGS:
            source = Path(raw) / experiment / setting
            missing = [c for c in cells(experiment, setting).index if not (source / f"{c}.csv.gz").exists()]
            need(not missing, len(missing), "calls missing in", source, "e.g.", missing[:1])
            summarize(experiment, setting, lambda row: pd.read_csv(source / f"{row['cell']}.csv.gz"), target)
            shutil.copyfile(data_dir() / experiment / setting / "cells.csv", Path(target) / experiment / setting / "cells.csv")
            print("written", Path(target) / experiment / setting, flush=True)


if __name__ == "__main__":
    need(len(sys.argv) == 3, "usage: summarize.py RAW_FOLDER TARGET_FOLDER")
    main(*sys.argv[1:])

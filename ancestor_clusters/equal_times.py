"""python ancestor_clusters/equal_times.py [--out FOLDER]   -> ancestor_clusters/out/main/results/equal_times.csv, survival_tail.csv

FOLDER must not be data/ancestor_clusters: the table equal_times.csv would replace the list of times of the same name, which this program reads
(only folders inside results/ are refused).

Mean activity and probability of extinction of clustered starts at the same times (Sec. IV A, Appendix D, Fig. 9), and the single-site survival
beyond the times at which it was fitted (Appendix D). Both tables are always written, so the outputs of groups T1-T4 of ancestor_clusters/run.py
and those of the cases cp-0.15 and fixed-base-OR (C1, C2, P1, P2; for survival_tail) are all needed.

data/ancestor_clusters/equal_times.csv lists the times: for each model and number of sites k, the recorded times closest to the 10%, 25%, 50%,
75% and 90% quantiles of the extinction time in the clustered runs behind Table VIII, and L_b, the largest lattice (20, 40, 80 or 160) for which
P(T_full <= t) lay between 5e-4 and 0.98 in groups C2 and P2 (empty if there is none).

At each time t the clustered runs (T3) give the fraction extinct P(T_C <= t) and the mean number n_C of active sites; single sites (T1) S1;
fully active lattices (T2) b(t) = -ln P(T_full <= t)/L_b^2 and the density rho_full (L = 160; for the contact process S1, its equal by duality);
100,000 surviving dual sets of that time (T4) H_C, with a new clustered start for every set. The four groups are independent of one another."""
import argparse
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
from common import need

TIMES = C.ROOT / "data" / "ancestor_clusters" / "equal_times.csv"
CASE = {"cp": "cp-0.15", "OR": "fixed-base-OR"}
RESAMPLES, SETS = 10000, 100000


def weights(name):
    """Weights of the 100 batches in every resample; every group of runs is resampled on its own, all its times with the same weights."""
    return np.random.default_rng(zlib.crc32(name.encode())).multinomial(100, np.full(100, 1 / 100), RESAMPLES) / 100


def batches(cell, start=1):
    """Batch means of survival and of the number of active sites [batches, times]."""
    d = (C.read_contact if C.cells().program[cell] == "contact_process" else C.read_trajectory)(C.output(cell))
    pick = (lambda x: x) if d["alive"].ndim == 2 else (lambda x: x[:, start])
    return pick(d["alive"]) / (d["runs"] / 100), pick(d["n"]) / (d["runs"] / 100)


def at(x, j):
    return x[:, j] if j < x.shape[1] else np.zeros(len(x))


def overlaps(cell, L, k, degree, seed):
    """H of the first SETS dual sets of a time, and their mean size. The sets may lie in several outputs (CELL, CELL-part1, ...)."""
    names = [cell, *sorted((c for c in C.cells().index if c.startswith(cell + "-part")), key=lambda c: int(c.split("-part")[1]))]
    with tempfile.NamedTemporaryFile(suffix=".shapes") as f:
        b = np.concatenate([np.fromfile(C.shapes(c), "<i4") for c in names])
        b.tofile(f.name)
        sizes, i = [], 0
        while i < len(b) and len(sizes) < SETS:
            sizes.append(b[i])
            i += 1 + 2 * b[i]
        need(len(sizes) == SETS, "too few dual sets:", cell)
        H = C.overlaps(f.name, L, k, 1, degree, seed, SETS)
    need(len(H) == SETS and (H >= k).all() and (H <= k * np.array(sizes, float)).all(), "overlaps of", cell)
    return H, np.mean(sizes)


def batch_means(x):
    i = np.arange(len(x)) % 100
    return np.bincount(i, x, 100) / np.bincount(i, minlength=100)


def comparison(times):
    rows = []
    one = {m: batches(f"T1-{c}")[0] for m, c in CASE.items()}
    full = {(m, L): batches(f"T2-{c}-{L}") for m, c in CASE.items() for L in (20, 40, 80, 160)}
    for x in times.itertuples():
        m, k, j, cell = x.model, x.k, x.time_index, f"{CASE[x.model]}-{x.k}"
        need(C.arguments(f"T3-{cell}")["L"] == x.L, "lattice size of", cell)
        S, n = batches(f"T3-{cell}", 0)
        extinct, active = 1 - at(S, j), at(n, j)
        survival = at(one[m], j)
        density = survival if m == "cp" else at(full[m, 160][1], j) / 160**2
        H, mean_N = overlaps(f"T4-{cell}-{x.u}", x.L, k, 4 if m == "cp" else 8, 13_900_000_000 + x.Index)
        ratio = active.mean() / (density.mean() * H.mean())
        ratio_se = np.sqrt(sum(v.var(ddof=1) / (len(v) * v.mean() ** 2) for v in (active, density, H)))  # of its logarithm, delta method
        row = dict(model=m, k=k, L=x.L, u=x.u, t=x.t, L_b=x.L_b, extinct=extinct.mean(), H_over_k=H.mean() / k, mean_N=mean_N, S1=survival.mean(),
                   activity_ratio=ratio, ln_activity_ratio_se=ratio_se, z=np.log(ratio) / ratio_se)
        if np.isfinite(x.L_b):
            L = int(x.L_b)
            alive = 1 - at(full[m, L][0], j)
            F, F_b = extinct.mean(), weights(f"cluster-{m}-{k}") @ extinct
            h, h_b = H.mean(), weights(f"shape-{m}-{k}-{x.u}") @ batch_means(H)
            with np.errstate(all="ignore"):
                b, b_b = -np.log(alive.mean()) / L**2, -np.log(weights(f"full-{m}-{L}") @ alive) / L**2
            row.update(exponent_ratio=-np.log(F) / (b * h), exponent_ratio_se=np.std(-np.log(F_b) / (b_b * h_b)),
                       difference=F - np.exp(-b * h), difference_se=np.std(F_b - np.exp(-b_b * h_b)),
                       difference_without_edge=F - np.exp(-b * k), difference_without_edge_se=np.std(F_b - np.exp(-b_b * k)))
        rows.append(row)
        print(f"{m}, k = {k}, u = {x.u}: activity ratio {ratio:.4f}, difference of the extinction probability {row.get('difference', np.nan):.4f}", flush=True)
    return pd.DataFrame(rows)


def tail():
    """C1 exp(-mu t), fitted to the single-site runs of C1 or P1, against S1 from the larger numbers of runs of T1 up to three decay times after
    the last time at which 2500 runs of the fit survive."""
    from estimators import case

    rows = []
    for name in CASE.values():
        l = case(name)
        S, _ = batches(f"T1-{name}")
        runs = int(C.arguments(f"T1-{name}")["runs"])
        t = np.arange(S.shape[1]) * float(C.arguments(f"T1-{name}").get("dt", 1))
        last = l.t[l.window[-1]]
        for delay in np.arange(0, 3.01, 0.5):
            time = np.round((last + delay / l.mu) / l.dt) * l.dt
            measured = np.interp(time, t, S.mean(0))
            rows.append(dict(case=name, mu_t=l.mu * time, survivors=int(round(measured * runs)), ratio=l.C1 * np.exp(-l.mu * time) / measured, ratio_se=(measured * runs) ** -0.5))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=C.OUTPUT / "main" / "results")
    folder = p.parse_args().out.resolve()
    need(not folder.is_relative_to(C.ROOT / "results"), "choose a folder outside results/")
    folder.mkdir(parents=True, exist_ok=True)
    for name, d in (("equal_times", comparison(pd.read_csv(TIMES))), ("survival_tail", tail())):
        d.to_csv(folder / f"{name}.csv", index=False, float_format="%.10g")
        print(name, len(d), "rows", flush=True)


if __name__ == "__main__":
    main()

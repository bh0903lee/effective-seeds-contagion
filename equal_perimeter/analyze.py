"""python equal_perimeter/analyze.py [--stage main|smoke] [--out FOLDER] [--results FOLDER] [--procs N]

Starts of equal perimeter (Sec. IV D, Appendix D, Table VII): reads FOLDER/dual.bin and FOLDER/direct_<start>.bin of a stage (default
FOLDER: equal_perimeter/out/STAGE) and writes the tables described in README.md to FOLDER/results. The outputs must have the arguments
of the stage (design.py) and the sites of the starts (geometry.py).

The effective numbers of seeds and the comparison of S1 use b(t) and S1(t) of the case cp-0.15 of ancestor_clusters/ through its
effective_seeds.py, which reads the outputs of the calls C1-0.15 and C2-0.15-* (python ancestor_clusters/run.py main C1-0.15 C2-0.15-).
Without these outputs the files effective_seeds, exponent_ratio and S1_check are not written. mu is read from
results/ancestor_clusters/laws.csv.

Notation: F_A(t) = P(T_A <= t), g(F) = ln(-ln F), d_F = g(F_A) - g(F_ref), d_H = ln(H_A/H_ref), D = d_F - d_H, R = d_F/d_H,
d_S = ln[(1-F_A)/(1-F_ref)], D_S = d_S - d_H. Errors: 2000 resamples of the 100 batches of runs. One vector of batch weights is
shared by all quantities of the dual sample and one, drawn independently, by all quantities of each start; ratios are formed
again in every resample. A standard error or interval is given only if the quantity is defined in every resample; the number of
resamples in which it is defined is stored next to it (columns ending in _valid)."""
import argparse
import json
import multiprocessing
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import design  # noqa: E402
from geometry import LABEL, ORDER  # noqa: E402
from readers import contact_hash, need, read_contact, read_direct, read_dual  # noqa: E402

# b(t), S1(t) and mu of the contact process at this distance from the critical point come from ancestor_clusters/
ANCESTOR = ROOT / "ancestor_clusters"
STORED = Path(os.environ.get("ANCESTOR_OUTPUT_DIR", ANCESTOR / "out"))  # main/C1-0.15.bin, main/C2-0.15-*.bin
LAWS = ROOT / "results" / "ancestor_clusters" / "laws.csv"
CELLS = ROOT / "data" / "ancestor_clusters" / "cells.csv"
CASE = "cp-0.15"
CASE_CELLS = ["C1-0.15"] + [f"C2-0.15-{L}" for L in (20, 40, 80, 160)]
BOOT_SEED, B = 20261231, 2000
STORED_STREAM = 8  # resampling stream of the single-site runs of ancestor_clusters/ (0: dual sample, 1..7: the starts)
TIMES = np.arange(4, 97, 4)
TIME = 48  # time of Table VII
BAND_TIMES = np.arange(24, 73, 4)  # times over which the largest deviations are taken (bands)
MAIN = [("V", "U"), ("W", "U"), ("C6", "U"), ("C4", "U"), ("S", "U")]
PAIRS = MAIN + [("Vp", "U"), ("W", "V"), ("Vp", "V")]
MIRROR = ("Vp", "V")
TARGETS = ["V", "W", "C6", "C4", "S", "Vp"]  # starts whose mean extinction time is predicted from that of U
FMT = "%.12g"
QUANTITIES = ("d_F", "d_H", "D", "rel", "R", "d_S", "D_S", "P", "ln_n", "I")


def weights(stream, batches):
    """Numbers of times each batch is drawn, for B resamples. stream 0: dual sample; 1..7: the starts in ORDER."""
    return np.random.default_rng([BOOT_SEED, stream]).multinomial(batches, np.full(batches, 1 / batches), B).astype(float)


def stat(v, vb):
    """Value, standard error, 95% percentile interval, and the number of resamples in which the quantity is defined. The error and
    the interval are given only if the value and all resamples are finite."""
    vb = np.asarray(vb, float)
    valid = int(np.isfinite(vb).sum())
    v = float(v) if np.isfinite(v) else np.nan
    if not np.isfinite(v) or valid < len(vb):
        return v, np.nan, np.nan, np.nan, valid
    lo, hi = np.percentile(vb, [2.5, 97.5])
    return v, float(np.std(vb, ddof=1)), float(lo), float(hi), valid


def finite(x):
    return np.where(np.isfinite(x), x, np.nan)


def g(F):
    with np.errstate(all="ignore"):
        return np.where((F > 0) & (F < 1), np.log(-np.log(F)), np.nan)


def log_survival(F):
    with np.errstate(all="ignore"):
        return np.where(F < 1, np.log1p(-F), np.nan)


def mu_value():
    need(LAWS.exists(), "missing file with mu:", LAWS)
    d = pd.read_csv(LAWS).set_index("case")
    need(CASE in d.index and np.isfinite(d.loc[CASE, "mu"]) and d.loc[CASE, "mu"] > 0, "no mu of", CASE, "in", LAWS)
    return float(d.loc[CASE, "mu"])


class Dual:
    """Overlap numbers and single-site survival from the dual sample, at the recorded times t = 0, dt, ..., with resamples."""

    def __init__(self, file):
        d = self.d = read_dual(file)
        need(d["sums"].shape[2] == len(ORDER), "the dual output must hold the seven starts in the order", ORDER)
        self.t = np.arange(d["nt"] + 1) * d["dt"]
        need(all(np.any(np.isclose(self.t, x)) for x in TIMES), "times 4..96 are not all recorded in", file)
        self.at = np.array([int(np.argmin(np.abs(self.t - x))) for x in TIMES])
        self.W = W = weights(0, d["batches"])
        used = d["used"].sum(0).astype(float)
        with np.errstate(all="ignore"):
            self.H = finite(d["sums"].sum(0) / used[:, None])
            self.Hb = finite(np.einsum("rb,bts->rts", W, d["sums"].astype(float)) / (W @ d["used"])[:, :, None])
            self.lnH, self.lnHb = np.log(self.H), np.log(self.Hb)
            self.second = d["products"].sum(0) / used[:, None, None]
            self.EK = d["sizes"].sum(0) / d["alive"].sum(0)
        self.used, self.alive = used, d["alive"].sum(0)
        self.S1, self.S1b = self.alive / d["runs"], (W @ d["alive"]) / d["runs"]

    def d_H(self, a, ref):
        """ln(H_a/H_ref) at TIMES and its resamples."""
        i, j = ORDER.index(a), ORDER.index(ref)
        return (self.lnH[:, i] - self.lnH[:, j])[self.at], (self.lnHb[:, :, i] - self.lnHb[:, :, j])[:, self.at]

    def d_H_delta(self, a, ref):
        """Standard error of d_H at TIMES from the second moments of the runs used, taken as independent:
        E[(X_a/H_a - X_ref/H_ref)^2]/m."""
        i, j = ORDER.index(a), ORDER.index(ref)
        H, M = self.H, self.second
        with np.errstate(all="ignore"):
            v = (M[:, i, i] / H[:, i] ** 2 + M[:, j, j] / H[:, j] ** 2 - 2 * M[:, i, j] / (H[:, i] * H[:, j])) / self.used
            return np.sqrt(np.maximum(v, 0))[self.at]


def check_dual(dual, stage):
    """The dual output was made with the arguments of the stage, from the sites of the starts in their order."""
    d, a = dual.d, design.dual_args(stage, ".")
    for key in ("runs", "batches", "L", "nt", "select", "seed"):
        need(d[key] == a[key], f"dual output: {key} is {d[key]}, the stage {stage} needs {a[key]}")
    need(d["lam"] == float(a["lambda"]) and d["dt"] == a["dt"], "dual output: lambda or dt differs from the design")
    need((d["k"] == design.K).all(), "dual output: a start does not have", design.K, "sites")
    need(d["site_hash"] == [design.coords_hash(n) for n in ORDER], "dual output: the starts are not those of geometry.py in the order", ORDER)
    need(np.array_equal(d["used"], np.minimum(d["alive"], d["select"])), "dual output: runs used differ from min(active runs, select)")
    need((d["alive"][:, 0] == d["runs"] // d["batches"]).all(), "dual output: runs at time 0")


def overlap_table(dual):
    """H_A(t) and S_1(t), each start once."""
    rows = []
    for i, a in enumerate(ORDER):
        for t, j in zip(TIMES, dual.at):
            H, S = stat(dual.H[j, i], dual.Hb[:, j, i]), stat(dual.S1[j], dual.S1b[:, j])
            rows.append(dict(start=a, t=int(t), active_runs=int(dual.alive[j]), runs_used=int(dual.used[j]), S1=S[0], S1_se=S[1], mean_K=dual.EK[j],
                             H=H[0], H_se=H[1], H_lo=H[2], H_hi=H[3], H_valid=H[4]))
    return pd.DataFrame(rows)


def prediction_table(dual):
    """d_H = ln(H_A/H_ref) of every contrast."""
    rows = []
    for a, ref in PAIRS:
        d, db = dual.d_H(a, ref)
        delta = dual.d_H_delta(a, ref)
        for n, t in enumerate(TIMES):
            x = stat(d[n], db[:, n])
            rows.append(dict(start=a, reference=ref, t=int(t), d_H=x[0], d_H_se=x[1], d_H_lo=x[2], d_H_hi=x[3], d_H_valid=x[4], d_H_se_delta=delta[n]))
    return pd.DataFrame(rows)


def stored_inputs():
    """The outputs of ancestor_clusters/ behind b(t) and S1(t) of the case are present and have their listed hashes."""
    need(CELLS.exists(), "missing list of simulator calls:", CELLS)
    cells = pd.read_csv(CELLS, keep_default_na=False).set_index("cell")
    for c in CASE_CELLS:
        file = STORED / "main" / f"{c}.bin"
        need(file.exists(), "missing output", f"{c}.bin", "(python ancestor_clusters/run.py main C1-0.15 C2-0.15-)")
        need(contact_hash(file) == cells.sha256[c], "output differs from its listed hash:", f"{c}.bin")


def stored_S1(times):
    """S_1 of the single-site runs of ancestor_clusters/ (call C1-0.15: other lattice size and time grid) at the given times: ln S_1 is
    interpolated with a cubic spline through the recorded times. Returns the values and their resamples (one weight vector for all times)."""
    from scipy.interpolate import CubicSpline
    cells = pd.read_csv(CELLS, keep_default_na=False).set_index("cell")
    file = STORED / "main" / "C1-0.15.bin"
    d = read_contact(file)
    t = np.arange(d["alive"].shape[1]) * float(json.loads(cells.arguments["C1-0.15"])["dt"])
    total = d["alive"].sum(0)
    ok = total >= 1000
    need(t[ok][-1] >= np.max(times), "stored S_1 does not reach the last time")
    resampled = (weights(STORED_STREAM, d["batches"]) @ d["alive"][:, ok]) / d["runs"]
    value = np.exp(CubicSpline(t[ok], np.log(total[ok] / d["runs"]))(times))
    return value, np.exp(CubicSpline(t[ok], np.log(resampled).T)(times)).T, d["runs"]


def S1_check(dual):
    """S_1(t) of the dual sample against S_1 of ancestor_clusters/. The error of the latter is that of the interpolated curve under
    resampling of its batches; the error of the interpolation itself and the other lattice size are not in z."""
    old, old_b, _ = stored_S1(TIMES.astype(float))
    rows = []
    for n, j in enumerate(dual.at):
        v, se = stat(dual.S1[j], dual.S1b[:, j])[:2]
        se_old = stat(old[n], old_b[:, n])[1]
        rows.append(dict(t=int(TIMES[n]), S1=v, S1_se=se, S1_stored=old[n], S1_stored_se=se_old, ratio=v / old[n], z=(v - old[n]) / np.hypot(se, se_old)))
    return pd.DataFrame(rows)


def ancestor_prediction():
    """The module effective_seeds of ancestor_clusters/ and its Prediction of the case."""
    folder = str(ANCESTOR)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    mine = sys.modules.pop("analyze", None)  # that module imports the analyze.py of its own folder
    try:
        import effective_seeds as E
    finally:
        sys.modules.pop("analyze", None)
        if mine is not None:
            sys.modules["analyze"] = mine
    p = E.Prediction(CASE, CASE)
    need(len(p.S1_b) == B and len(p.b_b) == B, "the resamples of ancestor_clusters/ do not number", B)
    return E, p


def absolute_prediction(dual):
    """exp[-b(t) H_A(t)] with b(t) of ancestor_clusters/: predicted median extinction time and effective number of seeds, Eq. (4), per
    start. ln H_A is interpolated linearly between the recorded times of the dual sample (constant after the last). As in
    effective_seeds.py, a predicted median is used only if 1/2 is at least the predicted probability at the first time at which b(t) is
    known, and at least the 99.5% quantile of its resamples (column known)."""
    E, p = ancestor_prediction()
    half = np.array([0.5])
    first = p.case.first
    rising = lambda F: np.maximum.accumulate(F, -1)
    rows, keep = [], {}
    for i, a in enumerate(ORDER):
        need(np.isfinite(dual.lnH[:, i]).all() and np.isfinite(dual.lnHb[:, :, i]).all(), "H is not defined at every time and in every resample")
        with np.errstate(all="ignore"):
            F = rising(np.exp(-np.exp(np.interp(p.t, dual.t, dual.lnH[:, i])) * p.b))
            Fb = rising(np.exp(-np.exp(np.array([np.interp(p.t, dual.t, v) for v in dual.lnHb[:, :, i]])) * p.b_b))
        known = bool(0.5 >= max(F[first], np.quantile(Fb[:, first], 0.995)))
        t = E.quantile(p.t, F, half)[0] if known else np.nan
        tb = np.array([E.quantile(p.t, f, half)[0] for f in Fb]) if known else np.full(B, np.nan)
        with np.errstate(all="ignore"):
            n = np.log(0.5) / p.log_one(t, p.S1)
            nb = np.array([np.log(0.5) / p.log_one(x, S) for x, S in zip(tb, p.S1_b)])
        keep[a] = (t, tb, n, nb)
        x, y = stat(t, tb), stat(n, nb)
        rows.append(dict(start=a, known=known, first_time_of_b=p.t[first], F_pred_at_first=F[first], t_half_pred=x[0], t_half_pred_se=x[1], k_eff_pred=y[0], k_eff_pred_se=y[1], valid=y[4]))
    return pd.DataFrame(rows), keep, (E, p)


class Direct:
    """Runs of one start: extinction times, and active runs and sites at TIMES, with the batch weights of its resamples."""

    def __init__(self, file, name):
        d = self.d = read_direct(file)
        self.name, self.runs, self.batches, self.T = name, d["runs"], d["batches"], d["T"]
        self.W = W = weights(1 + ORDER.index(name), d["batches"])
        j = np.rint(TIMES / d["dt"]).astype(int)
        need(np.allclose(j * d["dt"], TIMES), "times 4..96 are not recorded in", file)
        self.beyond = int((j >= d["alive"].shape[1]).sum())  # times after the last active run: no run is active
        column = lambda x: np.stack([x[:, i] if i < x.shape[1] else np.zeros(len(x), int) for i in j], 1)
        alive, sites = column(d["alive"]), column(d["n"])
        need(d["alive"][:, 0].sum() == d["runs"], "runs at time 0 in", file)
        self.F, self.Fb = 1 - alive.sum(0) / d["runs"], 1 - (W @ alive) / d["runs"]
        self.n, self.nb = sites.sum(0) / d["runs"], (W @ sites) / d["runs"]
        per = d["runs"] // d["batches"]
        self.T1 = np.bincount(np.arange(d["runs"]) % d["batches"], d["T"], d["batches"]) / per  # batch means of T
        self.mean, self.mean_b = self.T1.mean(), (W @ self.T1) / d["batches"]
        self.median = float(np.quantile(d["T"], 0.5, method="inverted_cdf"))


def check_direct(out, dual, stage):
    """Reads the outputs of the seven starts. Each must have the arguments and seed of its start in the stage, and the sites of that
    start, which are also those of its column of the dual output."""
    info = design.starts()[1]
    direct = {}
    for i, name in enumerate(ORDER):
        A = direct[name] = Direct(out / f"direct_{name}.bin", name)
        d, a = A.d, design.direct_args(stage, name, out)
        need(d["site_hash"] == design.coords_hash(name) == dual.d["site_hash"][i], f"direct_{name}: its sites are not those of the start {name} (site hash)")
        for key in ("runs", "batches", "L", "cap", "seed"):
            need(d[key] == a[key], f"direct_{name}: {key} is {d[key]}, the stage {stage} needs {a[key]}")
        need(d["lam"] == float(a["lambda"]) and d["dt"] == a["dt"], f"direct_{name}: lambda or dt differs from the design")
        need(all(d["geometry"][key] == info[name][key] for key in ("k", "P", "Q", "components", "active", "inactive")), "geometry of", name)
    return direct


class Transfer:
    """Mean extinction time of a start predicted from the measured distribution of U: F_raw(t) = F_U(t)^r(t), ln r linear between the
    knots and constant outside, made monotone by the running maximum. F_U is the step function of the extinction times of U; the
    raw curve is evaluated at both ends of every interval between neighbouring points of {0, extinction times, knots, extra}."""

    def __init__(self, T, batches, knots, extra=()):
        order = np.argsort(T, kind="stable")
        added = np.r_[0.0, knots, np.asarray(extra, float)]
        grid = np.r_[T[order], added]
        batch = np.r_[(np.arange(len(T)) % batches)[order], np.full(len(added), batches)]  # index `batches`: weight 0
        o = np.argsort(grid, kind="stable")
        self.g, self.batch, self.dx, self.knots, self.batches = grid[o], batch[o], np.diff(grid[o]), np.asarray(knots, float), batches

    def shift(self, w, lnr, detail=False):
        """Integral of (F~_A - F_U) dt for each row of lnr (values of ln r at the knots), for batch weights w. With detail: also the
        integral before the running maximum, the largest drop removed by it, and the part of the integral after the last knot."""
        c = np.cumsum(np.r_[w, 0.0][self.batch])
        p = c[:-1] / c[-1]
        with np.errstate(all="ignore"):
            lp = np.log(p)
        out = []
        for row in np.atleast_2d(lnr):
            if not np.isfinite(row).all():  # r is not defined at some knot: no prediction
                out.append((np.nan,) * 4 if detail else np.nan)
                continue
            r = np.exp(np.interp(self.g, self.knots, row))
            z = np.empty(2 * len(p))
            with np.errstate(all="ignore"):
                z[0::2], z[1::2] = np.exp(r[:-1] * lp), np.exp(r[1:] * lp)
            m = np.maximum.accumulate(z)
            mid = (m[0::2] + m[1::2]) / 2
            total = float(((mid - p) * self.dx).sum())
            if detail:
                late = self.g[:-1] >= self.knots[-1]
                out.append((total, float((((z[0::2] + z[1::2]) / 2 - p) * self.dx).sum()), float((m - z).max()), float(((mid - p) * self.dx)[late].sum())))
            else:
                out.append(total)
        return np.array(out)


_job = {}


def _transfer_block(rows):
    tr, W, lnr = _job["transfer"], _job["W"], _job["lnr"]
    return np.array([tr.shift(W[r], lnr[r]) for r in rows])


def _median_block(name):
    E, W, T = _job["E"], _job["weights"][name], _job["T"][name]
    return name, E.exact_quantile_resampled(T, W, np.array([0.5]))[:, 0]


def pool_map(function, items, procs):
    if procs <= 1:
        return [function(x) for x in items]
    with multiprocessing.get_context("fork").Pool(procs) as pool:
        return pool.map(function, items)


def transfer_table(dual, direct, mu, procs):
    """Measured mu (mean T_U - mean T_A) against the transfer prediction mu * integral (F~_A - F_U) dt. A resample in which H is not
    defined at some time gives no prediction (it is not replaced), and then no error is reported."""
    U = direct["U"]
    knots = TIMES.astype(float)
    tr = Transfer(U.T, U.batches, knots)
    lnr = np.stack([dual.d_H(a, "U")[0] for a in TARGETS])
    lnr_b = np.stack([dual.d_H(a, "U")[1] for a in TARGETS], 1)  # [B, targets, knots]
    ones = np.ones(U.batches)
    point = tr.shift(ones, lnr, detail=True)
    # the same integral on a finer grid: every interval halved, and a uniform grid of step 0.01
    fine = Transfer(U.T, U.batches, knots, np.r_[(tr.g[1:] + tr.g[:-1]) / 2, np.arange(0, tr.g[-1], 0.01)]).shift(ones, lnr)
    _job.update(transfer=tr, W=U.W, lnr=lnr_b)
    blocks = np.array_split(np.arange(B), max(1, min(B, 4 * procs)))
    boot = np.concatenate(pool_map(_transfer_block, blocks, procs))  # [B, targets]
    rows = []
    for i, a in enumerate(TARGETS):
        A = direct[a]
        measured = stat(mu * (U.mean - A.mean), mu * (U.mean_b - A.mean_b))
        predicted = stat(mu * point[i, 0], mu * boot[:, i])
        difference = stat(measured[0] - predicted[0], mu * (U.mean_b - A.mean_b) - mu * boot[:, i])
        rows.append(dict(start=a, mean_T_U=U.mean, mean_T_A=A.mean, measured=measured[0], measured_se=measured[1], predicted=predicted[0], predicted_se=predicted[1],
                         difference=difference[0], difference_se=difference[1], difference_lo=difference[2], difference_hi=difference[3], valid=difference[4],
                         predicted_before_maximum=mu * point[i, 1], gain_of_maximum=mu * (point[i, 0] - point[i, 1]), largest_drop=point[i, 2],
                         part_after_96=mu * point[i, 3], finer_grid_minus_this=mu * (fine[i] - point[i, 0])))
    return pd.DataFrame(rows)


def pair_arrays(dual, direct, a, ref):
    """Values at TIMES and their resamples for one pair of starts; NaN where a quantity is not defined (F = 0 or 1, no run used)."""
    A, R = direct[a], direct[ref]
    dH, dHb = dual.d_H(a, ref)
    with np.errstate(all="ignore"):
        q = dict(d_H=(dH, dHb), d_F=(g(A.F) - g(R.F), g(A.Fb) - g(R.Fb)), d_S=(log_survival(A.F) - log_survival(R.F), log_survival(A.Fb) - log_survival(R.Fb)),
                 ln_n=(np.log(A.n / R.n), np.log(A.nb / R.nb)), P=(A.F - R.F ** np.exp(dH), A.Fb - R.Fb ** np.exp(dHb)))
        q["D"] = (q["d_F"][0] - dH, q["d_F"][1] - dHb)
        q["D_S"] = (q["d_S"][0] - dH, q["d_S"][1] - dHb)
        q["I"] = (q["ln_n"][0] - dH, q["ln_n"][1] - dHb)
        q["R"] = (q["d_F"][0] / dH, q["d_F"][1] / dHb)
        q["rel"] = (np.expm1(q["D"][0]), np.expm1(q["D"][1]))
    return {key: tuple(finite(x) for x in v) for key, v in q.items()}


def g_se(F, N):
    """Standard error of g(F^) for N independent runs."""
    with np.errstate(all="ignore"):
        return np.sqrt((1 - F) / (N * F * np.log(F) ** 2))


def ratio_reported(pair, d_H):
    """R = d_F/d_H is given for V against U, and for another contrast only where d_H is clearly not zero: its 95% interval
    excludes zero and |d_H| is at least five standard errors. It is never given for the mirror image, where d_H is zero by symmetry."""
    if pair == MAIN[0]:
        return True
    v, se, lo, hi, _ = d_H
    return bool(pair != MIRROR and np.isfinite(se) and (lo > 0 or hi < 0) and abs(v) >= 5 * se)


def ratio_se_delta(d_F, se_F, d_H, se_H):
    """Standard error of d_F/d_H for independent d_F and d_H."""
    if not (np.isfinite(d_F) and np.isfinite(d_H) and d_H != 0):
        return np.nan
    return float(np.hypot(se_F / d_H, d_F * se_H / d_H**2))


def pair_rows(dual, direct, a, ref, q):
    A, R = direct[a], direct[ref]
    delta_H = dual.d_H_delta(a, ref)
    rows = []
    for n, t in enumerate(TIMES):
        row = dict(start=a, reference=ref, t=int(t), in_bands=bool(t in BAND_TIMES), F_reference=R.F[n], F_start=A.F[n],
                   g_defined=bool(0 < R.F[n] < 1 and 0 < A.F[n] < 1), in_window_of_U=bool(0.05 <= direct["U"].F[n] <= 0.95))
        s = {key: stat(q[key][0][n], q[key][1][:, n]) for key in QUANTITIES}
        row["R_reported"] = ratio_reported((a, ref), s["d_H"])
        if not row["R_reported"]:
            s["R"] = (np.nan, np.nan, np.nan, np.nan, 0)
        for key in QUANTITIES:
            v, se, lo, hi, valid = s[key]
            row.update({key: v, key + "_se": se, key + "_lo": lo, key + "_hi": hi, key + "_valid": valid})
        dF = float(np.hypot(g_se(A.F[n], A.runs), g_se(R.F[n], R.runs))) if row["g_defined"] else np.nan
        row.update(d_F_se_delta=dF, d_H_se_delta=delta_H[n], D_se_delta=float(np.hypot(dF, delta_H[n])),
                   R_se_delta=ratio_se_delta(row["d_F"], dF, row["d_H"], delta_H[n]) if row["R_reported"] else np.nan)
        rows.append(row)
    return rows


def band(cells):
    """Largest |value| M over a fixed set of cells [(label, value, resamples)], and the 95% quantile q of the largest deviation of the
    resamples from the values (simultaneous band value +- q; M lies in [max(0, M - q), M + q]). Computed only if every cell is
    defined in the data and in every resample; otherwise the numbers of defined cells and of complete resamples are returned."""
    v = np.array([c[1] for c in cells], float)
    b = np.stack([c[2] for c in cells], 1)
    whole = np.isfinite(b).all(1)
    out = dict(cells=len(cells), cells_defined=int(np.isfinite(v).sum()), complete_resamples=int(whole.sum()), largest=np.nan, at="", q95=np.nan, largest_lo=np.nan, largest_hi=np.nan)
    if out["cells_defined"] < len(cells) or not whole.all():
        return out
    q = float(np.quantile(np.abs(b - v).max(1), 0.95))
    i = int(np.argmax(np.abs(v)))
    M = float(abs(v[i]))
    out.update(largest=M, at=cells[i][0], q95=q, largest_lo=max(0.0, M - q), largest_hi=M + q)
    return out


def bands_table(Q, absolute_cells):
    fixed = [n for n, t in enumerate(TIMES) if t in BAND_TIMES]
    cells = lambda pairs, key: [(f"{a}-{r} t={TIMES[n]}", Q[a, r][key][0][n], Q[a, r][key][1][:, n]) for a, r in pairs for n in fixed]
    rows = []
    for name, pairs, keys in [("five starts against U", MAIN, ("D", "D_S", "I", "P"))] + [(f"{a} against {r}", [(a, r)], ("D", "D_S", "I", "P")) for a, r in MAIN] + \
            [("W against V", [("W", "V")], ("D", "D_S", "I", "d_F")), ("Vp against V", [MIRROR], ("d_F", "d_H", "I"))]:
        for key in keys:
            rows.append(dict(set=name, quantity=key, **band(cells(pairs, key))))
    rows.append(dict(set="seven starts", quantity="n_A - S1 H_A", **band(absolute_cells)))
    return pd.DataFrame(rows)


def identity_table(dual, direct):
    """n_A(t) of the direct runs against S_1(t) H_A(t) of the dual sample, for every start."""
    rows, cells = [], []
    for i, a in enumerate(ORDER):
        A = direct[a]
        for n, (t, j) in enumerate(zip(TIMES, dual.at)):
            xb = finite(A.nb[:, n] - dual.S1b[:, j] * dual.Hb[:, j, i])
            v, se, lo, hi, valid = stat(A.n[n] - dual.S1[j] * dual.H[j, i], xb)
            rows.append(dict(start=a, t=int(t), in_bands=bool(t in BAND_TIMES), n=A.n[n], S1_H=dual.S1[j] * dual.H[j, i], difference=v, difference_se=se, difference_lo=lo, difference_hi=hi,
                             difference_valid=valid, relative=v / (dual.S1[j] * dual.H[j, i])))
            if t in BAND_TIMES:
                cells.append((f"{a} t={t}", v, xb))
    return pd.DataFrame(rows), cells


def absolute_table(dual, direct, procs, keep, E, p):
    """Measured against predicted effective number of seeds at the median, and R_A = -ln F_A / (b H_A) at TIMES. b(t) is used only
    from the first time at which it is known; after the last such time it is the continuation used by effective_seeds.py (flagged)."""
    _job.update(E=E, weights={a: direct[a].W for a in ORDER}, T={a: direct[a].T for a in ORDER})
    medians = dict(pool_map(_median_block, list(ORDER), min(procs, len(ORDER))))
    half = np.array([0.5])
    first, last = p.t[p.case.first], p.t[p.case.last]
    inside = TIMES >= first
    rows, times = [], []
    with np.errstate(all="ignore"):
        ln_b = np.where(inside, np.interp(TIMES, p.t, np.log(p.b)), np.nan)
        ln_bb = np.where(inside, np.array([np.interp(TIMES, p.t, np.log(v)) for v in p.b_b]), np.nan)
    for i, a in enumerate(ORDER):
        A = direct[a]
        need(A.batches == 100, "the quantile routine of effective_seeds.py assumes 100 batches")
        t = E.exact_quantile(A.T, half)[0]
        need(t == A.median, "two definitions of the median")
        tb = medians[a]
        tp, tpb, m, mb = keep[a]
        with np.errstate(all="ignore"):
            n = np.log(0.5) / p.log_one(t, p.S1)
            nb = np.array([np.log(0.5) / p.log_one(x, S) for x, S in zip(tb, p.S1_b)])
            ratio = stat(np.log(n / m), finite(np.log(nb / mb)))
        x, y, z, u = stat(t, tb), stat(tp, tpb), stat(n, finite(nb)), stat(m, finite(mb))
        rows.append(dict(start=a, t_half=x[0], t_half_se=x[1], t_half_pred=y[0], t_half_pred_se=y[1], k_eff=z[0], k_eff_se=z[1], k_eff_pred=u[0],
                         k_eff_pred_se=u[1], ln_ratio=ratio[0], ln_ratio_se=ratio[1], ln_ratio_lo=ratio[2], ln_ratio_hi=ratio[3], ln_ratio_valid=ratio[4]))
        with np.errstate(all="ignore"):
            r, rb = finite(g(A.F) - ln_b - dual.lnH[dual.at, i]), finite(g(A.Fb) - ln_bb - dual.lnHb[:, dual.at, i])
            Fp = np.exp(-np.exp(ln_b + dual.lnH[dual.at, i]))
        for k, tt in enumerate(TIMES):
            v, se, lo, hi, valid = stat(r[k], rb[:, k])
            times.append(dict(start=a, t=int(tt), in_bands=bool(tt in BAND_TIMES), b_known=bool(inside[k]), b_continued=bool(tt > last), F=A.F[k], F_pred=Fp[k],
                              ln_ratio=v, ln_ratio_se=se, ln_ratio_lo=lo, ln_ratio_hi=hi, ln_ratio_valid=valid))
    return pd.DataFrame(rows), pd.DataFrame(times)


def starts_table():
    """What the starts share and where they differ, from their coordinates."""
    info = design.starts()[1]
    rows = []
    for a in ORDER:
        d = info[a]
        rows.append(dict(start=a, description=LABEL[a], sites=d["k"], perimeter=d["P"], components=d["components"], box_width=d["box"][0], box_height=d["box"][1],
                         active_2=d["active"][2], active_3=d["active"][3], active_4=d["active"][4], inactive_1=d["inactive"][1], inactive_2=d["inactive"][2],
                         dn_dt=d["n1"], d2n_dt2=d["n2"], d3n_dt3=d["n3"]))
    return pd.DataFrame(rows)


def analyze(out, results, stage, procs):
    save = lambda frame, name: frame.to_csv(results / f"{name}.csv", index=False, float_format=FMT)
    mu = mu_value()
    dual = Dual(out / "dual.bin")
    check_dual(dual, stage)
    direct = check_direct(out, dual, stage)
    results.mkdir(parents=True, exist_ok=True)
    save(starts_table(), "starts")
    save(overlap_table(dual), "overlap")
    save(prediction_table(dual), "prediction")

    Q = {pair: pair_arrays(dual, direct, *pair) for pair in PAIRS}
    table = pd.DataFrame([row for pair in PAIRS for row in pair_rows(dual, direct, *pair, Q[pair])])
    save(table, "contrasts")
    save(table[table.t == TIME], f"contrasts_t{TIME}")
    identity, cells = identity_table(dual, direct)
    save(identity, "identity")
    save(bands_table(Q, cells), "bands")
    means = pd.DataFrame([dict(start=a, seed=A.d["seed"], runs=A.runs, mean_T=A.mean, mean_T_se=stat(A.mean, A.mean_b)[1], median_T=A.median, largest_T=float(A.T.max()),
                               mu_mean_T_U_minus_this=mu * (direct["U"].mean - A.mean)) for a, A in direct.items()])
    save(means, "mean_times")
    save(transfer_table(dual, direct, mu, procs), "transfer")
    try:
        stored_inputs()
        absolute = True
    except ValueError as e:
        absolute = False
        print("effective_seeds, exponent_ratio and S1_check are not written:", e)
    if absolute:
        save(S1_check(dual), "S1_check")
        frame, keep, (E, p) = absolute_prediction(dual)
        seeds, ratio = absolute_table(dual, direct, procs, keep, E, p)
        save(seeds.merge(frame[["start", "known", "first_time_of_b", "F_pred_at_first"]], on="start", validate="one_to_one"), "effective_seeds")
        save(ratio, "exponent_ratio")
    r = table[table.t == TIME].iloc[0]
    print(f"t = {TIME}, {r.start} against {r.reference}: " + ", ".join(f"{key} = {r[key]:.5f} ({r[key + '_se']:.5f})" for key in ("d_F", "d_H", "D", "R")))
    print(f"tables written to {results}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=tuple(design.STAGES), default="main")
    p.add_argument("--out", type=Path)
    p.add_argument("--results", type=Path)
    p.add_argument("--procs", type=int, default=min(32, os.cpu_count() or 1))
    a = p.parse_args()
    out = (a.out or design.OUTPUT / a.stage).resolve()
    results = (a.results or out / "results").resolve()
    try:
        for kept in (ROOT / "data", ROOT / "results"):
            need(not results.is_relative_to(kept.resolve()), "choose a folder for the tables outside", kept)
        analyze(out, results, a.stage, a.procs)
    except ValueError as e:
        sys.exit(f"analyze.py: {e}")


if __name__ == "__main__":
    main()

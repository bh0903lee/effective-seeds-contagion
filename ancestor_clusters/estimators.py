"""Survival probabilities, decay rate, D, geometric factors and predicted extinction times.

Notation of the paper: S1(t), n1(t) survival probability and mean number of active sites from one active site; b(t) = -ln P(T_full <= t)/L^2
from fully active lattices; mu decay rate; C1 prefactor of S1; D from Eq. (D1). Standard errors come from 2000 resamples of the 100 batches of
runs of every cell; arrays with 2000 rows are such resamples (names ending in _b)."""
import functools
import json
import os
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
from common import MU_T, ROOT, need

B = 2000
TIMING = Path(os.environ.get("TIMING_OUTPUT_DIR", ROOT / "timing_scope" / "out")) / "main" / "raw"
CALIBRATED = Path(os.environ.get("CALIBRATED_OUTPUT_DIR", ROOT / "calibrated_equal" / "out")) / "main" / "raw"
MAIN = Path(os.environ.get("MAIN_OUTPUT_DIR", ROOT / "raw")) / "main"
OTHER_FOLDERS = 0x4782F8DB  # start value of the checksum that seeds the resampling of cells from other folders


def resampling(name, start=0):
    """Weights of the 100 batches in every resample; the seed is a checksum of the name."""
    return np.random.default_rng(zlib.crc32(name.encode(), start)).multinomial(100, np.full(100, 1 / 100), B) / 100


def batch_moments(T):
    i, runs = np.arange(len(T)) % 100, len(T) // 100
    return tuple(np.bincount(i, T**p, 100) / runs for p in (1, 2))


class Cell:
    """Batch means of one start: S survival, n active sites, T1 and T2 first two moments of the extinction time."""

    def __init__(self, name, start=1):
        self.name, self.args = name, C.arguments(name)
        if C.cells().program[name] == "contact_process":
            d = C.read_contact(C.output(name))
            pick = lambda x: x
            self.histogram, self.times, self.dt = d["histogram"], d["times"], float(self.args["dt"])
        else:
            d = C.read_trajectory(C.output(name))
            pick = lambda x: x[:, start]
            self.dt = 1.0
        runs = d["runs"] // 100
        self.S, self.n, self.runs = pick(d["alive"]) / runs, pick(d["n"]) / runs, d["runs"]
        self.T1, self.T2 = batch_moments(pick(d["T"]).astype(float)) if "T" in d else (pick(d["sums"]) / runs).T
        self.W = resampling(name + str(start))

    def b(self, x):
        return self.W @ x


class OtherCell(Cell):
    """A cell of timing_scope/ or calibrated_equal/ (their store of arrays). beta: the expected adoption probability, relative tolerance tol."""

    def __init__(self, folder, name, start, beta=None, tol=1e-7):
        file = folder / f"{name}.npz"
        need(file.exists(), "missing output, see README.md, section Ancestor clusters:", file)
        self.name, self.args, self.dt = name, json.loads(file.with_suffix(".json").read_text())["args"], 1.0
        found = float(self.args["rule"].split(",")[-1])
        need(not beta or abs(found / beta - 1) <= tol, "other adoption probability:", name, found, beta)
        with np.load(file) as d:
            T, x = d["T"][:, start].astype(float), d["traj"][:, start]
        runs = len(T) // 100
        self.runs, self.n, self.S = len(T), x[:, 0] / runs, x[:, 1] / runs
        self.T1, self.T2 = batch_moments(T)
        self.W = resampling(name + str(start), OTHER_FOLDERS)


class MainCell(Cell):
    """Extinction times of LOSS at matched extinction time in the main experiment (raw/main/, from analysis/rerun.py --save raw)."""

    def __init__(self, setting, L, arm):
        file = MAIN / setting / f"extinction_time-LOSS-{L}.csv.gz"
        need(file.exists(), "missing output, see README.md, section Ancestor clusters:", file)
        d = pd.read_csv(file)
        self.T1, self.T2 = batch_moments(d[d.arm == arm]["T"].values.astype(float))
        self.W = resampling(f"loss{setting}{L}{arm}")


def pad(x, n):
    return x[..., :n] if x.shape[-1] >= n else np.concatenate([x, np.zeros(x.shape[:-1] + (n - x.shape[-1],))], -1)


def late_window(t, S, alive, fallback):
    """Fit window: mu t >= 5 and at least 2500 surviving runs. Returns the window, whether it has at least eight times, mu and ln C1."""
    mu = -np.polyfit(t[fallback], np.log(S[fallback]), 1)[0]
    for _ in range(3):
        w = np.flatnonzero((alive >= 2500) & (t >= 5 / mu))
        ok = len(w) >= 8
        w = w if ok else fallback
        slope, constant = np.polyfit(t[w], np.log(S[w]), 1, w=alive[w] ** 0.5)
        mu = -slope
    return w, ok, mu, constant


class Case:
    """Model, rule and parameters: what is known from single active sites and fully active lattices alone.

    b(t): at each time from the largest lattice with 0.02 < P(T_full <= t) < 0.98 (b, for D) or 5e-4 < P < 0.98 (b_wide, for predicted
    extinction times; continued in proportion to S1 at later times, infinite before)."""

    def __init__(self, one, full):
        self.one = Cell(one)
        self.full = sorted((Cell(f) for f in full), key=lambda c: c.args["L"])
        self.dt, self.N, self.contact = self.one.dt, self.one.S.shape[1], one[0] == "C"
        self.S1, self.S1_b, self.n1, self.n1_b = self.one.S.mean(0), self.one.b(self.one.S), self.one.n.mean(0), self.one.b(self.one.n)
        t = self.t = np.arange(self.N) * self.dt
        empty = lambda shape: np.full(shape, np.nan)
        self.b, self.b_b, self.b_wide, self.b_wide_b = empty(self.N), empty((B, self.N)), empty(self.N), empty((B, self.N))
        self.lattices, old = [], None
        for c in self.full:
            V = int(c.args["L"]) ** 2
            F, Fb = 1 - pad(c.S.mean(0), self.N), 1 - pad(c.b(c.S), self.N)
            with np.errstate(all="ignore"):
                v, vb = -np.log(F) / V, -np.log(Fb) / V
            ok = (F > 0.02) & (F < 0.98)
            j = np.flatnonzero(ok & (old[0] if old else False))
            if len(j):
                r, rb = old[1][j] / v[j] - 1, old[2][:, j] / vb[:, j] - 1
                self.lattices.append(dict(L_small=old[3], L_large=int(c.args["L"]), t_from=t[j[0]], t_to=t[j[-1]], at_switch=r[0], at_switch_se=rb[:, 0].std(),
                                          mean=r.mean(), mean_se=rb.mean(1).std(), largest=np.abs(r).max()))
            old = (ok, v, vb, int(c.args["L"]))
            self.b[ok], self.b_b[:, ok] = v[ok], vb[:, ok]
            w = (F > 5e-4) & (F < 0.98)
            self.b_wide[w], self.b_wide_b[:, w] = v[w], vb[:, w]
        big = self.full[-1]
        self.V = int(big.args["L"]) ** 2
        self.rho, self.rho_b = pad(big.n.mean(0), self.N) / self.V, pad(big.b(big.n), self.N) / self.V
        self.alive = self.S1 * self.one.runs
        i = np.flatnonzero((self.alive >= 2500) & (t > 0))
        half = i[len(i) // 2 :]
        first = -np.polyfit(t[half[:-1]], np.log(self.S1[half[:-1]]), 1)[0]
        for _ in range(3):
            w = np.flatnonzero((self.alive >= 2500) & (t >= 5 / first))
            self.window_ok = len(w) >= 8
            w = w if self.window_ok else half
            first = -np.polyfit(t[w], np.log(self.S1[w]), 1, w=self.alive[w] ** 0.5)[0]
        self.window, h = w, self.alive[w] ** 0.5
        inverse = np.linalg.pinv(np.c_[t[w], np.ones(len(w))] * h[:, None])
        fit = lambda y: inverse @ (np.log(np.maximum(y, 1e-300)) * h).T
        x, xb = fit(self.S1[w]), fit(self.S1_b[:, w])
        self.mu, self.mu_b, self.C1, self.C1_b = -x[0], -xb[0], np.exp(x[1]), np.exp(xb[1])
        self.mu_n, self.mu_n_b = -fit(self.n1[w])[0], -fit(self.n1_b[:, w])[0]
        self.D_survival = self.level(self.S1, self.b, self.S1_b, self.b_b)
        self.D_number = self.level(self.n1, self.rho, self.n1_b, self.rho_b)
        self.ln_m = self.level(self.n1, self.S1, self.n1_b, self.S1_b)
        self.D, self.D_b = self.D_number["value"], self.D_number["b"]
        ok = np.flatnonzero(np.isfinite(self.b_wide))
        self.first, self.last = ok[0], ok[-1]
        need(len(ok) == self.last - self.first + 1, "gap in b(t)")
        e, eb = self.b_wide, self.b_wide_b
        e[self.last + 1 :] = self.S1[self.last + 1 :] * np.exp(-self.D_survival["value"])
        eb[:, self.last + 1 :] = self.S1_b[:, self.last + 1 :] * np.exp(-self.D_survival["b"])[:, None]
        e[: self.first] = np.inf
        eb[:, : self.first] = np.inf
        eb[~np.isfinite(eb)] = np.inf

    def level(self, a, b, ab, bb):
        """Mean of ln(a/b) in the fit window, weighted by the surviving runs, with the change between its two halves (drift)."""
        w = self.window
        i = w[np.isfinite(b[w]) & (b[w] > 0) & (ab[:, w] > 0).all(0) & np.isfinite(bb[:, w]).all(0) & (bb[:, w] > 0).all(0)]
        if len(i) < 4:
            return dict(value=np.nan, se=np.nan, b=np.full(B, np.nan), drift=np.nan, drift_se=np.nan)
        x, y, h = np.log(a[i] / b[i]), np.log(ab[:, i] / bb[:, i]), len(i) // 2
        mean = lambda z, j: np.average(z[..., j], axis=-1, weights=self.alive[i][j])
        first, second = slice(None, h), slice(h, None)
        return dict(value=mean(x, slice(None)), se=mean(y, slice(None)).std(), b=mean(y, slice(None)), drift=mean(x, second) - mean(x, first), drift_se=(mean(y, second) - mean(y, first)).std())

    def total(self, S):
        """E[T] from P(T > t): a sum over the steps, or the trapezoidal rule in continuous time."""
        return S.sum(-1) * self.dt - (self.dt / 2 if self.contact else 0)

    def independent(self, k):
        """E[T_ind], Eq. (D3), and its resamples."""
        return self.total(1 - (1 - self.S1) ** k), self.total(1 - (1 - self.S1_b) ** k)

    def predicted(self, ln_H, ln_H_b):
        """E[T_A], Eq. (D2), and its resamples."""
        return self.total(1 - np.exp(-np.exp(ln_H) * self.b_wide)), self.total(1 - np.exp(-np.exp(ln_H_b) * self.b_wide_b))


@functools.lru_cache(12)
def case(name):
    """Contact process: cp-<epsilon>. Carrier model: match-<setting>-<rule> (matched for L = 320), match160-<setting>-<rule> (for L = 160), fixed-base-<rule>, eps<epsilon>-base-OR."""
    if name[:3] == "cp-":
        e = name[3:]
        full = [f"C2-{e}-{L}" for L in (20, 40, 80, 160)] if e == "0.15" else [f"K2-{e}-{L}" for L in ((20,) if e in ("0.08", "0.3") else ()) + (40, 80, 160, 320)]
        return Case(f"C1-{e}", full)
    return Case(f"P1-{name}", [f"P2-{name}-{L}" for L in (20, 40, 80, 160)])


def beta(name):
    """Adoption probability of a case of the carrier model."""
    return float(C.arguments(f"P1-{name}")["rule"].split(",")[-1])


class Geometry:
    """ln H_A at the seven stored times, from about 5000 sampled ancestor clusters each, interpolated in time (constant outside), with
    resamples that add independent normal errors. One object is used for one table."""

    def __init__(self):
        self.random = np.random.default_rng(11)

    def factor(self, name, t, L, k, M, column=1):
        """column 1: H_A of M clusters; column 5: H_A/(k E[N])."""
        x, y, e = [], [], []
        for i, m in enumerate(MU_T):
            cell = f"K1-{name}-{m}"
            a, o = C.arguments(cell), C.overlap(C.shapes(f"K1-{name}-{m}"), L, k, M, 4 if name[:2] == "cp" else 8, 10_900_000_000 + i, 6000)
            x.append(int(a["times"]) * float(a.get("dt", 1)))
            y.append(np.log(o[column]))
            e.append(o[column + 1] / o[column])
        y, e = np.array(y), np.array(e)
        yb = y + e * self.random.standard_normal((B, len(y)))
        return np.interp(t, x, y), np.array([np.interp(t, x, v) for v in yb]), dict(zip(MU_T, y))


def pair(clustered, random, l):
    """Measured quantities of a clustered and a random start, and their resamples. mudT: mu Delta T; Lam: late deficit."""
    TC, TR, cb, rb = clustered.T1.mean(), random.T1.mean(), clustered.b(clustered.T1), random.b(random.T1)
    n = min(clustered.n.shape[1], random.n.shape[1])
    t = np.arange(n) * clustered.dt
    w = (t >= 0.4 * TR) & (t <= 0.8 * TR)
    deficit = lambda a, b: np.log(b[..., w].sum(-1) / a[..., w].sum(-1))
    c, r = clustered.n[:, :n], random.n[:, :n]
    b = dict(TC=cb, TR=rb, Lam=deficit(clustered.b(c), random.b(r)))
    q = dict(TC=TC, TC_se=cb.std(), TR=TR, TR_se=rb.std(), y=1 - TC / TR, y_se=(1 - cb / rb).std(), mudT=l.mu * (TR - TC), mudT_se=(l.mu_b * (rb - cb)).std(),
             Lam=deficit(c.mean(0), r.mean(0)), Lam_se=b["Lam"].std())
    q["gumbel_C"], q["gumbel_R"] = (l.mu**2 * (x.T2.mean() - x.T1.mean() ** 2) / (np.pi**2 / 6) for x in (clustered, random))
    return q, b

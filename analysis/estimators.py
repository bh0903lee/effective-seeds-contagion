"""Estimators: critical points, placement effect, matching allowances and simultaneous intervals."""
import functools

import numpy as np
import pandas as pd
from scipy import stats

from common import CONFIG, cells, data_dir, moments, need


# Critical points
def curvature(t, y, window):
    """Late minus early log-log slope over [w/64, w/8] and [w/8, w]; negative below and positive above criticality.
    Only the record up to w is used. A curve with no active site at w gives the sentinel -1000."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    need(np.isfinite(y).all() and (y >= 0).all() and (np.diff(t) > 0).all(), "a curve needs finite, nonnegative values at increasing times")
    need(t[0] <= window / 64 and window <= t[-1], "the window is not covered by the recorded times")
    inside = t <= window
    need(t[inside][-1] == window, "no recorded time at the end of the window")
    t, y = t[inside], y[inside]
    if y[-1] <= 0:
        return -1e3
    at = lambda x: np.interp(np.log(x), np.log(t), np.log(np.maximum(y, 1e-300)))
    return (at(window) - at(window / 8)) / np.log(8) - (at(window / 8) - at(window / 64)) / np.log(8)


def root(betas, k):
    """Adoption probability at the sign change of the curvature, by linear interpolation. Needs finite, nonzero curvatures on the whole grid,
    exactly one sign change, from negative to positive, and absolute curvatures of at most 2.5 on both sides of it; else nan."""
    order = np.argsort(betas)
    betas, k = np.asarray(betas, float)[order], np.asarray(k, float)[order]
    if not np.isfinite(k).all() or (k == 0).any():
        return np.nan
    i = np.flatnonzero(np.sign(k[:-1]) != np.sign(k[1:]))
    if len(i) != 1 or k[i[0]] > 0 or max(abs(k[i[0]]), abs(k[i[0] + 1])) > 2.5:
        return np.nan
    i = i[0]
    return betas[i] - k[i] * (betas[i + 1] - betas[i]) / (k[i + 1] - k[i])


def estimate(curves, window, resamples=0, rng=None):
    """curves: list of (beta, times, rows x times), the rows being single runs or batch means. Returns the estimate and its values in bootstrap
    resamples of the rows."""
    betas = [c[0] for c in curves]
    value = lambda pick: root(betas, [curvature(t, a[pick(len(a))].mean(0), window) for _, t, a in curves])
    return value(slice), np.array([value(lambda n: rng.integers(n, size=n)) for _ in range(resamples)])


@functools.lru_cache(None)
def _curves(setting, mode):
    d = pd.read_csv(data_dir() / "main" / setting / f"critical_{mode}.csv.gz")
    batches = [c for c in d.columns if c.startswith("b")]
    return {c: (g.t.values.astype(float), g[batches].dropna(axis=1).values.T, int(g.runs.iloc[0])) for c, g in d.groupby("cell", sort=False)}


def curves(setting, mode, rule, L, step="critical"):
    """Mean number of active sites by batch of runs (rows) and time (columns), for every adoption probability of one curve set."""
    calls = cells("main", setting)
    prefix = {"critical": "", "preliminary": "preliminary-"}[step] + f"{mode}-{rule}-{L}-"
    out = []
    for name in calls.index[calls.index.str.startswith(prefix)]:
        t, sums, runs = _curves(setting, mode)[name]
        out.append((calls.beta[name], t, sums * (len(sums) / runs)))
    need(out, "no curves", setting, prefix)
    return out


@functools.lru_cache(None)
def resampling(setting):
    """Standard errors of the eight estimates of every rule from resamples of whole runs, and how many resamples gave an estimate."""
    d = pd.read_csv(data_dir() / "main" / setting / "critical_point_errors.csv", float_precision="round_trip")
    return d.set_index(["rule", "run", "L", "window"])


def statistical_error(center, decay, spreading, minimum=None):
    """Relative statistical error of the center from the resampling of its two estimates. A share of valid resamples below the minimum
    is an error: the spread of the remaining ones would understate the uncertainty."""
    minimum = CONFIG["main"]["critical"]["minimum_valid_share"] if minimum is None else minimum
    for r in (decay, spreading):
        need(np.isfinite(r["standard_error"]) and r["valid"] >= minimum * r["resamples"], f"only {r['valid']} of {r['resamples']} resamples give an estimate")
    return float(np.hypot(decay["standard_error"], spreading["standard_error"]) / 2 / center)


def combine(estimates, decay, spreading):
    """Center (mean of the two named estimates), their relative gap, and the largest relative deviation d_r of all estimates."""
    need(np.isfinite(list(estimates.values())).all(), "an estimate of the critical point is missing", estimates)
    v = [estimates[decay], estimates[spreading]]
    center = float(np.mean(v))
    return center, abs(v[0] - v[1]) / center, max(abs(x / center - 1) for x in estimates.values())


@functools.lru_cache(None)
def critical_points(setting):
    """Center, the eight estimates, largest relative deviation d_r and statistical error s_r of every rule. s_r comes from
    resampling whole runs (critical_points.py --raw) and is read from data/."""
    z = CONFIG["main"]
    large, small = z[setting]["critical_L"]
    decay, spreading = ("decay", large, z["critical"]["decay_steps"]), ("spreading", large, z["critical"]["spreading_steps"])
    out = {}
    for rule in z["rules"]:
        e = {}
        for mode in ("decay", "spreading"):
            for L in (large, small):
                c = curves(setting, mode, rule, L)
                full = c[0][1][-1]
                for window in (full, full / 2):
                    e[mode, L, int(window)] = estimate(c, window)[0]
        center, gap, systematic = combine(e, decay, spreading)
        additional = estimate(curves(setting, "decay", rule, large), z["critical"]["additional_window"])[0]
        need(np.isfinite(additional), "no estimate in the additional window", setting, rule)
        errors = resampling(setting)
        out[rule] = dict(center=center, gap=gap, systematic=systematic, estimates=e, additional=additional,
                         statistical=statistical_error(center, errors.loc[(rule, *decay)], errors.loc[(rule, *spreading)]))
    return out


def preliminary_center(setting, rule):
    """Mean of the decay and the spreading estimate of the preliminary runs, which centers the grid of the critical-point runs."""
    L = CONFIG["main"][setting]["preliminary"]["L"]
    v = []
    for mode in ("decay", "spreading"):
        c = curves(setting, mode, rule, L, "preliminary")
        v.append(estimate(c, c[0][1][-1])[0])
    need(np.isfinite(v).all(), "no preliminary estimate", setting, rule)
    return float(np.mean(v))


# Placement effect
@functools.lru_cache(None)
def effect(experiment, setting, cell):
    """y = 1 - E[T_C]/E[T_R] with its delta-method standard error, and the mean extinction time tau of the random start."""
    m = moments(experiment, setting, cell)
    c, r = m["C"], m["R"]
    row = cells(experiment, setting).loc[cell]
    need(max(c["longest"], r["longest"]) <= row.steps, "a run was still active at the last step", cell)
    need(c["runs"] == r["runs"] == row.runs, "runs missing", cell)
    return dict(placement_effect(c, r), beta=row.beta, runs=r["runs"])


def placement_effect(c, r):
    """y and its delta-method standard error from the moments of the extinction times of independent runs from C and R."""
    need(c["mean"] > 0 and r["mean"] > 0, "mean extinction times must be positive")
    ratio = c["mean"] / r["mean"]
    return dict(y=1 - ratio, se=ratio * np.hypot(c["se"] / c["mean"], r["se"] / r["mean"]), tau=r["mean"], tau_se=r["se"])


def grid(x, y, x0):
    """x in increasing order with y; finite values, no ties, and x0 inside the range of x."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    need(x.ndim == 1 and x.shape == y.shape and len(x) >= 2, "a grid needs at least two points")
    need(np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(x0), "a value on the grid is not finite")
    order = np.argsort(x)
    x, y = x[order], y[order]
    need((np.diff(x) > 0).all(), "two grid points coincide")
    need(x[0] <= x0 <= x[-1], "target outside the simulated range")
    return x, y


def log(values):
    v = np.asarray(values, float)
    need(np.isfinite(v).all() and (v > 0).all(), "a logarithm needs positive, finite values", v)
    return np.log(v)


def interpolate(x, y, x0):
    """Piecewise-linear interpolation; an x0 outside the simulated range is an error."""
    x, y = grid(x, y, x0)
    return float(np.interp(x0, x, y))


def local_slope(x, y, x0):
    """Largest absolute two-point slope over the grid segment that contains x0 and its two neighbors. If x0 is a grid value,
    the segment that ends at x0 counts as containing it."""
    x, y = grid(x, y, x0)
    slopes = abs(np.diff(y) / np.diff(x))
    i = np.clip(np.searchsorted(x, x0), 1, len(x) - 1)
    return slopes[max(0, i - 2):i + 1].max()


def time_allowance(points, measured, target, z):
    """Matching allowance u_r at matched extinction time."""
    slope = local_slope(log([g["tau"] for g in points]), log([g["y"] for g in points]), log(target))
    return slope * (abs(log(measured["tau"] / target)) + z * measured["tau_se"] / measured["tau"])


def bonferroni(contrasts, level=0.05):
    return float(stats.norm.ppf(1 - level / contrasts / 2))


def interval(a, b, allowance, z):
    """Contrast 100(y_a/y_b - 1) with its interval, in percent. Both effects must be positive: the interval is built for log(y_a/y_b)."""
    need(all(np.isfinite([v["y"], v["se"]]).all() and v["y"] > 0 and v["se"] >= 0 for v in (a, b)), "a contrast needs two positive effects with finite errors")
    need(np.isfinite([allowance, z]).all() and allowance >= 0 and z > 0, "allowance or quantile")
    center = np.log(a["y"] / b["y"])
    half = z * np.hypot(a["se"] / a["y"], b["se"] / b["y"]) + allowance
    return tuple(100 * np.expm1([center, center - half, center + half]))


def step_cells(experiment, setting, prefix):
    index = cells(experiment, setting).index
    return list(index[index.str.startswith(prefix)])

"""Discount experiment: eleven rules at the extinction-time targets of the main experiment (Sec. VI D, Appendices F and I).

summaries() evaluates the estimates and contrasts for all settings and sizes. See check_results.py."""
import functools

import numpy as np
from scipy.optimize import brentq, linprog

import cells as D
import estimators as E
from common import CONFIG, SETTINGS, SIZES, arrivals, calibration_counts, need, walk, weights
from main_experiment import percent

RULES = ["OR", "FADE_0.2", "FADE_0.4", "FADE_0.6", "FADE_1", "FADE_delta", "FADE", "XOR", "COIN", "COIN_delta", "COIN_tot"]
FIXED_F = ["OR", "FADE_0.2", "FADE_0.4", "FADE_0.6", "FADE_1"]
SHARE_DELTA = [("XOR", "FADE_delta"), ("XOR", "COIN_delta"), ("COIN_delta", "FADE_delta")]
FAMILY = [("FADE_0.2", "OR"), ("FADE_0.4", "FADE_0.2"), ("FADE_1", "FADE_0.4"), ("XOR", "FADE_0.2"), *SHARE_DELTA, ("XOR", "FADE"), ("XOR", "COIN_tot"), ("COIN_tot", "FADE"), ("XOR", "OR")]
FURTHER = [("FADE_0.6", "FADE_0.4"), ("FADE_1", "FADE_0.6"), ("FADE_delta", "OR"), ("FADE", "FADE_delta"), ("FADE", "OR"), ("COIN_tot", "OR")]
Z = E.bonferroni(CONFIG["discount"]["contrasts"])


def matched(setting, rule, L):
    return E.effect("discount", setting, f"extinction_time-{rule}-{L}")


@functools.lru_cache(None)
def parameters(setting):
    return D.discount_parameters(setting)


@functools.lru_cache(None)
def discounts(setting, rule, L):
    """Placement discount delta, clustered-start discount D_C and total discount D_tot."""
    w = weights(rule, parameters(setting)[rule], walk(setting)[0])
    c, r = D.mean_arrivals("discount", setting, f"first_step-{L}")
    n = calibration_counts(setting).values[1:].astype(float)
    return dict(delta=D.placement_discount(c, r, w), D_C=1 - (c * w).sum() / c.sum(), D_tot=1 - (n * w).sum() / n.sum())


@functools.lru_cache(None)
def allowance(setting, rule, L):
    grid = [E.effect("discount", setting, c) for c in E.step_cells("discount", setting, f"grid-{rule}-{L}-")]
    return E.time_allowance(grid, matched(setting, rule, L), D.discount_target(setting, L), Z)


def reported(setting, a, b):
    """XOR is compared with FADE_0.2 where the latter has the smaller placement discount (base and slow)."""
    return (a, b) != ("XOR", "FADE_0.2") or all(discounts(setting, b, L)["delta"] < discounts(setting, a, L)["delta"] for L in SIZES)


def delta_slope(setting, a, b, L):
    """Largest absolute local slope of log y on delta along the fixed-f points, around the midpoint of the two discounts."""
    x, y = [discounts(setting, r, L)["delta"] for r in FIXED_F], E.log([matched(setting, r, L)["y"] for r in FIXED_F])
    return E.local_slope(x, y, (discounts(setting, a, L)["delta"] + discounts(setting, b, L)["delta"]) / 2)


def contrast(setting, a, b, L, sampling_error=False):
    u = allowance(setting, a, L) + allowance(setting, b, L)
    if (a, b) in SHARE_DELTA:
        difference = abs(discounts(setting, a, L)["delta"] - discounts(setting, b, L)["delta"])
        if sampling_error:
            difference += Z * delta_difference_error(setting, a, b, L)
        u += delta_slope(setting, a, b, L) * difference
    return E.interval(matched(setting, a, L), matched(setting, b, L), u, Z)


def delta_difference_error(setting, a, b, L):
    """Delta-method standard error of delta_a - delta_b; the rules share the first-step runs."""
    ell = walk(setting)[0]
    n = arrivals("discount", setting, f"first_step-{L}")
    totals = {k: [v[:, 1:] @ weights(r, parameters(setting)[r], ell) for r in (a, b)] + [v[:, 1:].sum(1).astype(float)] for k, v in n.items()}
    variance = 0
    for start, sign in (("C", 1), ("R", -1)):
        reference = totals[start][2] / totals[start][2].mean()
        influence = 0
        for k, s in ((0, 1), (1, -1)):
            ratio = (totals["C"][k].mean() / totals["R"][k].mean()) / (totals["C"][2].mean() / totals["R"][2].mean())
            influence = influence - s * sign * ratio * (totals[start][k] / totals[start][k].mean() - reference)
        variance += influence.var(ddof=1) / len(influence)
    return np.sqrt(variance)


def deviation(setting, rule, L, x):
    """y/y_line - 1, where log y_line is the piecewise-linear interpolation of log y through the fixed-f points at the rule's discount x, and
    the half-width of the band of log(y/y_line)."""
    xs = [discounts(setting, r, L)[x] for r in FIXED_F]
    fits = [matched(setting, r, L) for r in FIXED_F]

    need(np.isfinite(xs).all() and (np.diff(xs) > 0).all(), "the discounts of the fixed-f points must increase", setting, L, x)

    def line(x0):
        need(xs[0] <= x0 <= xs[-1], "discount outside the fixed-f points", setting, L, x, x0)
        i = min(int(np.searchsorted(xs, x0, side="right")) - 1, len(xs) - 2)
        u = (x0 - xs[i]) / (xs[i + 1] - xs[i])
        mix = lambda f: ((1 - u) * f(i), u * f(i + 1))
        return sum(mix(lambda k: E.log(fits[k]["y"]))), np.hypot(*mix(lambda k: fits[k]["se"] / fits[k]["y"])), sum(mix(lambda k: allowance(setting, FIXED_F[k], L)))

    leave_one_out = abs(E.log(matched(setting, "FADE_delta", L)["y"]) - line(discounts(setting, "FADE_delta", L)[x])[0])
    m = matched(setting, rule, L)
    log_y, se, u = line(discounts(setting, rule, L)[x])
    return np.expm1(E.log(m["y"]) - log_y), Z * np.hypot(se, m["se"] / m["y"]) + leave_one_out + u + allowance(setting, rule, L)


def nonincreasing_range(setting, L):
    """Smallest and largest delta of contamination probabilities 1 = w_1 >= w_2 >= ... >= 0 with the total transmission of XOR.
    For a trial ratio q the linear program finds the extreme of C.w - q R.w; its zero in q is the extreme ratio."""
    c, r = D.mean_arrivals("discount", setting, f"first_step-{L}")
    m = calibration_counts(setting).values[1:].astype(float)
    m = m / m.sum()
    J = len(m)
    need(J >= 2 and m[0] > 0 and r.sum() > 0 and c.sum() > 0, "arrival counts", setting, L)
    limits = dict(A_ub=np.diff(np.eye(J), axis=0), b_ub=np.zeros(J - 1), A_eq=np.vstack([np.eye(J)[0], m]), b_eq=[1, m[::2].sum()], bounds=[(0, 1)] * J)
    reference = c.sum() / r.sum()

    def extreme(q, sign):
        solution = linprog(sign * (c - q * r), **limits)
        need(solution.success, "linear program", solution.message)
        return solution.fun

    v = [1 - brentq(extreme, 1e-4, 0.2, args=(s,)) / reference for s in (1, -1)]
    return min(v), max(v)


def summaries():
    """name -> records, one per combination of setting, size, rule or contrast."""
    out = {k: [] for k in ("discount_rules", "discount_contrasts", "discount_deviations", "nonincreasing_discounts")}
    for s in SETTINGS:
        for L in SIZES:
            for r in RULES:
                m = matched(s, r, L)
                out["discount_rules"].append(dict(setting=s, L=L, rule=r, parameter=None if r in ("OR", "XOR") else parameters(s)[r], y=m["y"], standard_error=m["se"], **discounts(s, r, L)))
            low, high = nonincreasing_range(s, L)
            out["nonincreasing_discounts"].append(dict(setting=s, L=L, lowest_delta=low, highest_delta=high, delta_XOR=discounts(s, "XOR", L)["delta"]))
            for family, contrasts in (("yes", FAMILY), ("no", FURTHER)):
                out["discount_contrasts"] += [dict(contrast=f"{a}:{b}", setting=s, L=L, family=family, **percent(contrast(s, a, b, L))) for a, b in contrasts if reported(s, a, b)]
            for x in ("delta", "D_C", "D_tot"):
                for r in ("XOR", "COIN", "COIN_delta", "COIN_tot", "FADE"):
                    v, band = deviation(s, r, L, x)
                    out["discount_deviations"].append(dict(at_equal=x, rule=r, setting=s, L=L, deviation_percent=100 * v, band_log_percent=100 * band))
    return out

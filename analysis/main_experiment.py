"""Main experiment: five rules, three settings, L = 160 and 320, matched distance and matched extinction time (Secs. III C, VI A, VI C; Appendices A, E, F, I).

summaries() evaluates the estimates and contrasts for all settings and sizes. See check_results.py."""
import functools

import numpy as np

import cells as D
import estimators as E
from common import CONFIG, MAIN_RULES, SETTINGS, SIZES, arrivals, walk, weights

M = CONFIG["main"]
CONTRASTS = [("XOR", "OR"), ("COIN", "OR"), ("FADE", "OR"), ("XOR", "COIN"), ("XOR", "FADE"), ("XOR", "LOSS"), ("LOSS", "OR")]
Z = E.bonferroni(M["contrasts"])
EPS = M["eps_matched"]


@functools.lru_cache(None)
def grid(setting, rule, L):
    """Effects on the grid of relative distances eps."""
    return {e: E.effect("main", setting, f"distance-{rule}-{L}-{e}") for e in M["eps"]}


def matched(setting, rule, L):
    return E.effect("main", setting, f"extinction_time-{rule}-{L}")


def distance_allowance(setting, rule, L, eps=EPS, shift=1, additional=False, adjacent=False):
    """u_r at matched distance. shift multiplies d_r, additional includes the estimate of the additional window in d_r, and adjacent
    takes the slope from the two grid segments next to eps instead of three."""
    c, g = E.critical_points(setting)[rule], grid(setting, rule, L)
    e, y = np.array(M["eps"]), E.log([g[k]["y"] for k in M["eps"]])
    slope = E.local_slope(e, y, eps)
    if adjacent:
        i = M["eps"].index(eps)
        slope = max(abs(np.diff(y)[i - 1:i + 1] / np.diff(e)[i - 1:i + 1]))
    d = c["systematic"]
    if additional:
        d = max(d, abs(c["additional"] / c["center"] - 1))
    return slope * (1 - eps) * (shift * d + Z * c["statistical"])


def time_allowance(setting, rule, L):
    return E.time_allowance(list(grid(setting, rule, L).values()), matched(setting, rule, L), D.main_target(setting, L), Z)


def contrast_distance(setting, a, b, L, eps=EPS, **check):
    u = sum(distance_allowance(setting, r, L, eps, **check) for r in (a, b))
    return E.interval(grid(setting, a, L)[eps], grid(setting, b, L)[eps], u, Z)


def contrast_time(setting, a, b, L):
    return E.interval(matched(setting, a, L), matched(setting, b, L), time_allowance(setting, a, L) + time_allowance(setting, b, L), Z)


def first_step(setting, L):
    """q_r (first-step transmission from the clustered over that from the random start) and delta_r for the rules with weights."""
    ell = walk(setting)[0]
    a = arrivals("main", setting, f"first_step-{L}")
    c, r = a["C"].sum(0)[1:], a["R"].sum(0)[1:]
    out = {}
    for rule in ("OR", "COIN", "XOR", "FADE"):
        w = weights(rule, D.main_parameter(setting, rule), ell)
        out[rule] = dict(q=(c * w).sum() / (r * w).sum(), delta=D.placement_discount(c, r, w), C=(c * w).sum(), R=(r * w).sum())
    return out


def first_step_shares(setting, L):
    """Share of first-step arrivals by number of active departures n, among arrivals with n >= 1."""
    a = arrivals("main", setting, f"first_step-{L}")
    return {k: v.sum(0)[1:] / v.sum(0)[1:].sum() for k, v in a.items()}


def record(e):
    return dict(beta=e["beta"], tau=e["tau"], y=e["y"], standard_error=e["se"])


def percent(v):
    return dict(zip(("contrast_percent", "low_percent", "high_percent"), v))


CHECKS = {"none": {}, "additional window 2048": dict(additional=True), "additional window and adjacent slope": dict(additional=True, adjacent=True), "doubled shift": dict(shift=2)}


def summaries():
    """name -> records, one per combination of setting, size, rule or contrast."""
    out = {k: [] for k in ("critical_points", "critical_point_estimates", "placement_effects", "contrasts_main", "contrasts_checks", "placement_effects_by_distance",
                           "contrasts_by_distance", "first_step_transmission", "first_step_shares")}
    for s in SETTINGS:
        for r, c in E.critical_points(s).items():
            out["critical_points"].append(dict(setting=s, rule=r, beta_c=c["center"], gap_percent=100 * c["gap"], statistical_error_percent=100 * c["statistical"],
                                               systematic_shift_percent=100 * c["systematic"], additional_window_2048_percent=100 * (c["additional"] / c["center"] - 1)))
            for (mode, L, window), b in c["estimates"].items():
                v = E.resampling(s).loc[(r, mode, L, window)]
                out["critical_point_estimates"].append(dict(setting=s, rule=r, run=mode, L=L, window=window, beta_c=b, deviation_percent=100 * (b / c["center"] - 1),
                                                            standard_error=v.standard_error, resamples=int(v.resamples), valid_resamples=int(v.valid)))
        for L in SIZES:
            for r in MAIN_RULES:
                out["placement_effects"] += [dict(matching="extinction time", setting=s, L=L, rule=r, **record(matched(s, r, L))),
                                             dict(matching="distance", setting=s, L=L, rule=r, **record(grid(s, r, L)[EPS]))]
                out["placement_effects_by_distance"] += [dict(setting=s, L=L, rule=r, epsilon=e, **record(v)) for e, v in grid(s, r, L).items()]
            for r, v in first_step(s, L).items():
                out["first_step_transmission"].append(dict(setting=s, L=L, rule=r, q=v["q"], delta=v["delta"], y_matched_extinction_time=matched(s, r, L)["y"]))
            for start, v in first_step_shares(s, L).items():
                out["first_step_shares"] += [dict(setting=s, L=L, start=start, departures=n, share_percent=100 * x) for n, x in enumerate(v, 1)]
            for a, b in CONTRASTS:
                key = dict(contrast=f"{a}:{b}", setting=s, L=L)
                out["contrasts_main"] += [dict(key, matching="distance", **percent(contrast_distance(s, a, b, L))), dict(key, matching="extinction time", **percent(contrast_time(s, a, b, L)))]
                out["contrasts_checks"] += [dict(key, check=name, **percent(contrast_distance(s, a, b, L, **k))) for name, k in CHECKS.items()]
                out["contrasts_by_distance"] += [dict(key, epsilon=e, **percent(contrast_distance(s, a, b, L, e))) for e in M["eps"]]
    return out

"""The simulator calls of both experiments, derived from config/experiments.json and the results of the earlier steps.

Main experiment, per setting:
    preliminary       decay and spreading runs on one lattice; their estimates center the grids of `critical`
    fade_calibration  arrivals near the critical point of XOR; they give f of FADE and h of COIN_tot
    critical          decay and spreading runs on two lattices
    distance          extinction times at beta = beta_c (1 - eps) on the grid of eps
    extinction_time   extinction times at the beta interpolated for the common target tau*
    first_step        first-step arrivals by number of active departures
Discount experiment, per setting:
    calibration       first-step arrivals that give f of FADE_delta and h of COIN_delta
    first_step        the same counts with new random numbers
    locate            bisection of beta that places the grid
    grid              extinction times at five adoption probabilities
    extinction_time   extinction times at the interpolated beta

    python analysis/cells.py       compares the derived calls with data/*/*/cells.csv
"""
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import estimators as E
from common import (COLUMNS, CONFIG, DISCOUNT_RULES, EXPERIMENTS, MAIN_RULES, ROOT, SETTINGS, SIZES, arrivals, calibration_counts, cells, initial_sites,
                    need, restricted_mean, walk, weights)

MAIN, DISCOUNT = CONFIG["main"], CONFIG["discount"]


def call(name, mode, L, rule, parameter, beta, k, runs, steps, seed):
    return dict(zip(COLUMNS, (name, mode, L, rule, float(parameter), float(beta), k, runs, steps, seed)))


# Calibrated parameters
def fade_parameter(setting):
    """f of FADE: the same expected number of contaminated arrivals as XOR in the calibration runs, rounded to four decimals."""
    n = calibration_counts(setting)
    ell = walk(setting)[0]
    m = n.loc[1:ell].values.astype(float)
    need(len(m) == ell and m[0] > 0 and m[1:].sum() > 0, "calibration counts", setting)
    total = m[::2].sum()
    return round(brentq(lambda f: (m * weights("FADE", f, ell)).sum() - total, 0, 1), 4)


def main_parameter(setting, rule):
    return {"OR": 0, "XOR": 0, "COIN": MAIN["coin_h"], "LOSS": MAIN["loss_c"]}[rule] if rule != "FADE" else fade_parameter(setting)


def placement_discount(clustered, random, w):
    """delta: 1 - q_r/q_OR from arrivals after n >= 1 active departures and contamination probabilities w."""
    need(all(np.isfinite(v).all() and (v >= 0).all() for v in (clustered, random, w)), "arrivals and probabilities must be nonnegative")
    need(clustered.sum() > 0 and random.sum() > 0 and (random * w).sum() > 0, "no contaminated arrivals from one of the starts")
    return 1 - ((clustered * w).sum() / (random * w).sum()) / (clustered.sum() / random.sum())


def mean_arrivals(experiment, setting, cell):
    a = arrivals(experiment, setting, cell)
    return a["C"].mean(0)[1:], a["R"].mean(0)[1:]


def discount_parameters(setting):
    """Parameter of every rule of the discount experiment; f or h is rounded to four decimals."""
    ell = walk(setting)[0]
    counts = [mean_arrivals("discount", setting, f"calibration-{L}") for L in SIZES]
    delta = lambda rule, p: np.mean([placement_discount(c, r, weights(rule, p, ell)) for c, r in counts])
    goal = delta("XOR", 0)
    m = calibration_counts(setting).loc[1:ell].values.astype(float)
    out = {"OR": 0, "XOR": 0, "COIN": MAIN["coin_h"], "FADE": fade_parameter(setting)}
    out["FADE_delta"] = round(brentq(lambda f: delta("FADE", f) - goal, 1e-9, 1), 4)
    out["COIN_delta"] = round(brentq(lambda h: delta("COIN", h) - goal, 1e-9, 1), 4)
    out["COIN_tot"] = round((m[::2].sum() - m[0]) / m[1:].sum(), 4)
    for rule in DISCOUNT_RULES:
        if rule not in out:
            out[rule] = float(rule.split("_")[1])
    return out


# Targets and interpolated adoption probabilities
def main_target(setting, L):
    """tau*: geometric mean over the five rules of the mean extinction time of the random start at eps = 0.15."""
    return float(np.exp(np.mean([np.log(E.effect("main", setting, f"distance-{r}-{L}-{MAIN['eps_matched']}")["tau"]) for r in MAIN_RULES])))


def discount_target(setting, L):
    return round(main_target(setting, L), 4)


def matched_beta(experiment, setting, rule, L, target):
    names = E.step_cells(experiment, setting, f"{'distance' if experiment == 'main' else 'grid'}-{rule}-{L}-")
    g = [E.effect(experiment, setting, c) for c in names]
    return round(float(np.exp(E.interpolate(E.log([x["tau"] for x in g]), E.log([x["beta"] for x in g]), E.log(target)))), 8)


# Lists of calls
def main_cells(setting):
    z, s = MAIN, MAIN[setting]
    out = []
    p = s["preliminary"]
    for i, r in enumerate(z["rules"]):
        for j, b in enumerate(p["beta"][r]):
            for m, mode in enumerate(("decay", "spreading")):
                out.append(call(f"preliminary-{mode}-{r}-{p['L']}-{b:.6f}", mode, p["L"], r, main_parameter(setting, r), b, 0, p[f"{mode}_runs"], p["steps"],
                                p["seed"] + 10000 * i + 100 * j + m))
    f = z["fade_calibration"]
    out.append(call("fade_calibration", "arrivals", f["L"], "XOR", 0, s["fade_calibration"]["beta"], 0, f["runs"], f["steps"], s["fade_calibration"]["seed"]))
    c = z["critical"]
    for i, r in enumerate(z["rules"]):
        grid = np.round(np.linspace(1 - c["half_width"], 1 + c["half_width"], c["points"]) * E.preliminary_center(setting, r), 6)
        for l, L in enumerate(s["critical_L"]):
            for j, b in enumerate(grid):
                for m, mode in enumerate(("decay", "spreading")):
                    steps = c["decay_steps"] if mode == "decay" else c["spreading_steps"]
                    if l:
                        steps = min(steps, c["smaller_lattice_steps"])
                    out.append(call(f"{mode}-{r}-{L}-{b:.6f}", mode, L, r, main_parameter(setting, r), b, 0, c[f"{mode}_runs"], steps, s["seed"] + 10000 * i + 1000 * l + 100 * j + m))
    centers = E.critical_points(setting)
    for i, r in enumerate(z["rules"]):
        for l, L in enumerate(SIZES):
            for j, e in enumerate(z["eps"]):
                runs = z["distance_runs_matched"] if e == z["eps_matched"] else z["distance_runs"]
                out.append(call(f"distance-{r}-{L}-{e}", "extinction", L, r, main_parameter(setting, r), round(centers[r]["center"] * (1 - e), 8), initial_sites(L), runs, CONFIG["step_limit"],
                                s["seed"] + 5000000 + 100000 * i + 1000 * l + j))
    for i, r in enumerate(z["rules"]):
        for l, L in enumerate(SIZES):
            b = matched_beta("main", setting, r, L, main_target(setting, L))
            out.append(call(f"extinction_time-{r}-{L}", "extinction", L, r, main_parameter(setting, r), b, initial_sites(L), z["extinction_time_runs"], CONFIG["step_limit"],
                            s["seed"] + 8000000 + 100000 * i + 1000 * l))
    for l, L in enumerate(SIZES):
        out.append(call(f"first_step-{L}", "arrivals", L, "OR", 0, 0.05, initial_sites(L), z["first_step_runs"], 1, s["seed"] + 9000000 + l))
    return out


def discount_cells(setting):
    z, seed = DISCOUNT, DISCOUNT[setting]["seed"]
    parameter = discount_parameters(setting)
    target = {L: discount_target(setting, L) for L in SIZES}
    out = []
    for step, base in (("calibration", 7500000), ("first_step", 7000000)):
        for l, L in enumerate(SIZES):
            out.append(call(f"{step}-{L}", "arrivals", L, "OR", 0, 0.05, initial_sites(L), z["first_step_runs"], 1, seed + base + 1000 * l))
    located = {}
    s = z["locate"]
    for i, r in enumerate(z["rules"]):
        for l, L in enumerate(SIZES):
            low, high = (DISCOUNT[setting]["beta_reference"] * x for x in s["bracket"])
            steps = int(round(s["horizon_factor"] * target[L]))
            for j in range(s["points"]):
                b = round((low * high) ** 0.5, 8)
                name = f"locate-{r}-{L}-{j:02d}"
                out.append(call(name, "extinction", L, r, parameter[r], b, initial_sites(L), s["runs"], steps, seed + 1000000 + 100000 * i + 1000 * l + j))
                low, high = (low, b) if restricted_mean("discount", setting, name, steps) > target[L] else (b, high)
            located[r, L] = round((low * high) ** 0.5, 8)
    for i, r in enumerate(z["rules"]):
        for l, L in enumerate(SIZES):
            for j, x in enumerate(z["grid"]["factors"]):
                out.append(call(f"grid-{r}-{L}-{j}", "extinction", L, r, parameter[r], round(located[r, L] * x, 8), initial_sites(L), z["grid"]["runs"], CONFIG["step_limit"],
                                seed + 3000000 + 100000 * i + 1000 * l + j))
    for i, r in enumerate(z["rules"]):
        for l, L in enumerate(SIZES):
            out.append(call(f"extinction_time-{r}-{L}", "extinction", L, r, parameter[r], matched_beta("discount", setting, r, L, target[L]), initial_sites(L), z["extinction_time_runs"],
                            CONFIG["step_limit"], seed + 5000000 + 100000 * i + 1000 * l))
    return out


def derived(experiment, setting):
    out = pd.DataFrame({"main": main_cells, "discount": discount_cells}[experiment](setting))
    need(out.cell.is_unique and out.seed.is_unique, "duplicate cell or seed")
    return out


def check():
    for experiment in EXPERIMENTS:
        for setting in SETTINGS:
            stored, new = cells(experiment, setting)[COLUMNS].reset_index(drop=True), derived(experiment, setting)
            need(stored.equals(new.astype(stored.dtypes)), "derived calls differ from cells.csv", experiment, setting)
            print(f"{experiment} {setting}: {len(new)} simulator calls follow from the configuration and the earlier steps")
    rates = pd.read_csv(ROOT / "config" / "matched_rates.csv", float_precision="round_trip")
    for r in rates.itertuples():
        c = cells("discount", r.setting).loc[f"extinction_time-{r.rule}-{r.L}"]
        need((c.beta, c.parameter, discount_target(r.setting, r.L)) == (r.beta, r.parameter, r.target), "config/matched_rates.csv differs", r)
    print(f"config/matched_rates.csv: {len(rates)} rows follow from the discount experiment")


if __name__ == "__main__":
    sys.exit(check())

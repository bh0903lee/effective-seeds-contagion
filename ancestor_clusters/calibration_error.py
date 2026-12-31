"""Sampling error of the calibrated parameters f and h, carried to the contrasts between XOR and the four calibrated rules.

    python ancestor_clusters/calibration_error.py [--out FOLDER]   (default: ancestor_clusters/out/main/results; uses data/ and the simulator only)

Total transmission (FADE, COIN_tot): the 16 calibration runs of XOR are repeated with their seeds, compared with the stored counts and resampled.
Placement discount (FADE_delta, COIN_delta): 100 batches of the 10,000 one-step runs per start and lattice are resampled. The slope of ln y with the
parameter is the difference quotient between the neighboring rules of the same family."""
import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import cells as D  # noqa: E402
import common as A  # noqa: E402

RESAMPLES = 2000


def solve(f):
    return brentq(f, 1e-9, 1)


def table():
    rows, random = [], np.random.default_rng(7)
    for s in A.SETTINGS:
        ell = A.walk(s)[0]
        w = lambda rule, p=0: A.weights(rule, p, ell)
        out = pd.read_csv(io.BytesIO(A.simulate(s, A.cells("main", s).loc["fade_calibration"])))
        n = out.pivot(index="run", columns="j", values="n").reindex(columns=range(1, ell + 1)).values.astype(float)
        A.need((n.sum(0) == A.calibration_counts(s).loc[1:ell].values).all(), "calibration counts differ", s)

        def total(m):
            goal = m @ w("XOR")
            return solve(lambda f: m @ w("FADE", f) - goal), solve(lambda h: goal - m @ w("COIN", h))

        runs = len(n)
        value = dict(zip(("FADE", "COIN_tot"), total(n.sum(0))))
        b = np.array([total(n[random.integers(0, runs, runs)].sum(0)) for _ in range(RESAMPLES)])
        se = dict(zip(("FADE", "COIN_tot"), b.std(0) * (runs / (runs - 1)) ** 0.5))

        arrivals = [tuple(A.arrivals("discount", s, f"calibration-{L}")[a][:, 1:] for a in "CR") for L in A.SIZES]
        discount = lambda means, v: np.mean([1 - ((c @ v) / (r @ v)) / (c.sum() / r.sum()) for c, r in means])

        def equal_discount(means):
            goal = discount(means, w("XOR"))
            return solve(lambda f: discount(means, w("FADE", f)) - goal), solve(lambda h: goal - discount(means, w("COIN", h)))

        value.update(zip(("FADE_delta", "COIN_delta"), equal_discount([(c.mean(0), r.mean(0)) for c, r in arrivals])))
        batches = [[x[: len(x) // 100 * 100].reshape(100, -1, ell).mean(1) for x in p] for p in arrivals]
        b = np.array([equal_discount([tuple(x[random.integers(0, 100, 100)].mean(0) for x in p) for p in batches]) for _ in range(RESAMPLES)])
        se.update(zip(("FADE_delta", "COIN_delta"), b.std(0)))

        used = D.discount_parameters(s)
        A.need(all(abs(value[r] - used[r]) < 1e-4 for r in value), "calibrated parameters differ", s)
        for L in A.SIZES:
            y = {}
            for r in A.DISCOUNT_RULES:
                m = A.moments("discount", s, f"extinction_time-{r}-{L}")
                y[r] = 1 - m["C"]["mean"] / m["R"]["mean"]
            fade = [(0, "OR"), *((used[r], r) for r in ("FADE_0.2", "FADE_0.4", "FADE_0.6", "FADE", "FADE_1"))]
            coin = [(1, "OR"), *((used[r], r) for r in ("COIN_tot", "COIN"))] + ([(used["COIN_delta"], "COIN_delta")] if abs(used["COIN_delta"] - 0.5) > 0.03 else [])
            for r in ("FADE", "COIN_tot", "FADE_delta", "COIN_delta"):
                family = sorted(g for g in (fade if r[0] == "F" else coin) if g[1] != r)
                low, high = [g for g in family if g[0] < used[r]], [g for g in family if g[0] > used[r]]
                a, c = (low[-1], high[0]) if low and high else family[:2]
                slope = (np.log(y[c[1]]) - np.log(y[a[1]])) / (c[0] - a[0])
                contrast, error = 100 * (y["XOR"] / y[r] - 1), 100 * abs(slope) * se[r]
                rows.append(dict(setting=s, L=L, rule=r, parameter=used[r], parameter_se=se[r], slope=slope, contrast_percent=contrast, calibration_se_percent=error, ratio=abs(contrast) / error))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "out" / "main" / "results")
    folder = A.new_output(p.parse_args().out)
    folder.mkdir(parents=True, exist_ok=True)
    table().to_csv(folder / "calibration_error.csv", index=False, float_format="%.10g")
    print("calibration_error written")

"""python ancestor_clusters/assumptions.py [--out FOLDER]   -> ancestor_clusters/out/main/results/{late_form, area_law_clusters, area_law_limit,
slope_choices, average_in_exponent, gap_sampling}.csv

How far the assumptions of the predictions hold (Secs. IV A, IV C, VI E, Appendix D). Run it after analyze.py, whose tables conditions and
contact_distance it reads from FOLDER; it needs the same simulator outputs.

late_form            contrasts of the seven rules if b(t) is replaced by its late form S1(t) exp(-D), and their signs from D alone
area_law_clusters    -ln P(T_C <= t)/[k b(t)] at the median extinction time of compact clusters, OR and XOR at fixed beta
area_law_limit       its extrapolation to large k, linear in 1/sqrt(k)
slope_choices        slope of D with ln(1/epsilon) for other choices of points, weights, fit window and critical point
average_in_exponent  effect of averaging H_A over starts of one type inside the exponential of Eq. (8)
gap_sampling         largest difference between P(T_C <= t) and the law of k_eff(1/2) independent seeds, and the size of this difference that
                     sampling produces if the two laws are equal"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
from analyze import ORDER
from common import LAMBDA_C, MU_T, SETTINGS, need
from effective_seeds import Prediction, exact_quantile, quantile, starts
from estimators import B, Cell, Geometry, case, late_window

MEDIAN = np.array([0.5])


def late_form(conditions):
    m, rows, geometry = conditions.set_index(["setting", "rule"]), [], Geometry()
    for s in SETTINGS:
        reference, y = case(f"match-{s}-OR"), {}
        h = geometry.factor(f"match-{s}-OR", reference.t, 320, 1024, 1)[0]
        for r in ORDER:
            l = case(f"match-{s}-{r}")
            H = np.exp(np.interp(l.t, reference.t, h))
            late = np.where(np.arange(l.N) < l.first, np.inf, l.S1 * np.exp(-l.D))
            y[r] = dict(measured=m.y_320[s, r], D=l.D, **{n: 1 - l.total(1 - np.exp(-H * b)) / m.TR_320[s, r] for n, b in (("predicted", l.b_wide), ("predicted_late_form", late))})
        for i, first in enumerate(ORDER):
            for second in ORDER[i + 1 :]:
                a, b = (first, second) if first == "XOR" else (second, first)  # in a pair with XOR, XOR is a
                rows.append(dict(setting=s, a=a, b=b, dD=y[a]["D"] - y[b]["D"], **{n: 100 * (y[a][n] / y[b][n] - 1) for n in ("measured", "predicted", "predicted_late_form")}))
    return pd.DataFrame(rows)


def area_law():
    rows, ratios = [], {}
    for series, name, geometry_of, k, L, clustered, _ in starts():
        if series != "number" or name[:2] == "cp":
            continue
        l, t = Prediction(name, geometry_of), np.arange(clustered.S.shape[1]) * clustered.dt
        median, median_b = quantile(t, 1 - clustered.S.mean(0), MEDIAN)[0], [quantile(t, 1 - S, MEDIAN)[0] for S in clustered.b(clustered.S)]
        first = l.case.first
        with np.errstate(all="ignore"):
            b = lambda values, time: np.exp(np.interp(time, l.t[first:], np.log(values[first:])))
            q, q_b = np.log(2) / (k * b(l.b, median)), np.array([np.log(2) / (k * b(v, x)) for v, x in zip(l.b_b, median_b)])
        ratios[name, k] = q, q_b
        rows.append(dict(case=name, k=k, t=median, ratio=q, ratio_se=np.nanstd(q_b)))
    limits = []
    for name in dict.fromkeys(r["case"] for r in rows):
        for sizes in ((1024, 4096, 16384), (256, 1024, 4096, 16384)):
            A, w = np.c_[np.ones(len(sizes)), 1 / np.sqrt(sizes)], 1 / np.array([np.nanstd(ratios[name, k][1]) for k in sizes])
            fit = lambda v: np.linalg.lstsq(A * w[:, None], v * w, rcond=None)[0]
            x, x_b = fit(np.array([ratios[name, k][0] for k in sizes])), np.array([fit(np.array([ratios[name, k][1][i] for k in sizes])) for i in range(B)])
            limits.append(dict(case=name, smallest_k=sizes[0], limit=x[0], limit_se=np.nanstd(x_b[:, 0]), slope=x[1], slope_se=np.nanstd(x_b[:, 1])))
    return pd.DataFrame(rows), pd.DataFrame(limits)


def slope_choices(distances):
    c = distances[distances.flat & (distances.eps <= 0.15)].sort_values("eps").reset_index(drop=True)
    halves = []
    for e, D in zip(c.eps, c.D):
        x = Cell(f"C1-{e:g}")
        S, n = x.S.mean(0), x.n.mean(0)
        alive, t = S * x.runs, np.arange(len(S)) * x.dt
        i = np.flatnonzero(alive >= 2500)
        w = late_window(t, S, alive, i[len(i) // 2 :])[0]
        mean = lambda j: np.average(np.log(n[j] / S[j]), weights=alive[j])
        need(abs(mean(w) - D) < 1e-6, "D of", e)
        halves.append((mean(w[: len(w) // 2]), mean(w[len(w) // 2 :])))
    halves, rows, error = np.array(halves), [], np.maximum(np.maximum(c.D_se, c.drift.abs() / 2), 0.003).values
    every, eps, D = slice(None), c.eps.values, c.D.values

    def fit(choice, use=every, eps=eps, D=D, equal=False):
        s = np.ones(len(eps))[use] if equal else error[use]
        A = np.c_[tuple([np.log(1 / eps[use]), np.ones(len(s))] + [eps[use]] * corrected)] / s[:, None]
        covariance = np.linalg.inv(A.T @ A)
        rows.append(dict(choice=choice, term_linear_in_epsilon=corrected, points=len(s), slope=(covariance @ A.T @ (D[use] / s))[0], slope_se=np.nan if equal else covariance[0, 0] ** 0.5))

    for corrected in (True, False):
        fit("as in the paper")
        fit("equal weights", equal=True)
        fit("first half of the fit window", D=halves[:, 0])
        fit("second half of the fit window", D=halves[:, 1])
        for n in (1, 2):
            fit(f"without the {n} closest", slice(n, None))
            fit(f"without the {n} farthest", slice(None, -n))
        for shift in (-3e-5, 3e-5):
            fit(f"critical point shifted by {shift:+.0e}", eps=1 - (1 - eps) * LAMBDA_C / (LAMBDA_C + shift))
    return pd.DataFrame(rows)


def average_in_exponent():
    """OR in base at beta = 0.042534: 200 starts of each type against two groups of 2000 ancestor clusters. The covariance between the groups gives
    the variance of H_A between starts without the sampling error of the clusters."""
    l, rows = case("fixed-base-OR"), []
    for name, L, k, M in (("compact", 320, 1024, 1), ("4 clusters", 320, 1024, 4), ("16 clusters", 320, 1024, 16), ("64 clusters", 320, 1024, 64), ("256 clusters", 320, 1024, 256),
                          ("random", 320, 1024, 1024), ("random", 160, 256, 256)):
        t, mean, variance, single = [], [], [], []
        for m in MU_T:
            cell = f"K1-fixed-base-OR-{m}"
            H = C.overlaps_of_starts(C.shapes(cell), L, k, M, 8, 13_950_000_000 + 100 * k + 10 * M, 4000, 200)
            t.append(float(C.arguments(cell)["times"]))
            mean.append(H.mean())
            variance.append(np.cov(H.T)[0, 1])
            single.append(H.mean(1))
        H, v, b = np.exp(np.interp(l.t, t, np.log(mean))), np.maximum(np.interp(l.t, t, variance), 0), np.where(np.isfinite(l.b_wide), l.b_wide, 0)
        known = np.isfinite(l.b_wide)
        change = np.where(known, np.exp(-b * H) * b**2 * v / 2, 0)  # second order in the variation of H_A
        each = np.array([np.exp(np.interp(l.t, t, np.log(x))) for x in np.array(single).T])
        direct = np.where(known, np.exp(-b * each).mean(0) - np.exp(-b * each.mean(0)), 0)
        rows.append(dict(start=name, L=L, k=k, clusters=M, variation_of_H=np.sqrt(max(variance[4], 0)) / mean[4], largest_change=change.max(), largest_change_direct=direct.max(),
                         change_of_mean_time=-change.sum(), mean_time=l.total(1 - np.exp(-np.where(known, b, np.inf) * H))))
    return pd.DataFrame(rows)


def gap_sampling():
    rows = []
    for series, name, geometry_of, k, L, clustered, _ in starts():
        if series != "number" or k != 16384 or name not in ("cp-0.15", "fixed-base-OR"):
            continue
        p = Prediction(name, geometry_of)
        n = min(clustered.S.shape[1], len(p.t))
        t, runs, contact = p.t[:n], clustered.runs, name[:2] == "cp"

        def largest(F, median, S):
            S = np.minimum(S[:n], 1 - 1e-16)
            seeds = np.log(0.5) / np.log1p(-np.exp(np.interp(median, t, np.log(S))))
            return seeds, np.abs(F - np.exp(seeds * np.log1p(-S)))[1:].max()

        F = 1 - clustered.S.mean(0)[:n]
        median = exact_quantile(C.read_contact(C.output(clustered.name))["T"], MEDIAN)[0] if contact else quantile(t, F, MEDIAN)[0]
        seeds, gap = largest(F, median, p.S1)
        random, S = np.random.default_rng([20261227, 5, k]), np.minimum(p.S1[:n], 1 - 1e-16)
        law = np.exp(seeds * np.log1p(-S))
        law[0] = 0
        step = np.maximum(np.diff(np.r_[law, 1.0]), 0)
        step /= step.sum()
        sampled = []
        for i in range(B):  # runs drawn from the law of the independent seeds; S1 is resampled as well
            if contact:
                u = np.sort(random.random(runs))
                G = np.searchsorted(u, law, side="right") / runs
                m = np.interp(-np.log(-np.expm1(np.log(u[(runs - 1) // 2]) / seeds)), -np.log(S), t)
            else:
                G = np.cumsum(np.r_[0, random.multinomial(runs, step)])[:n] / runs
                m = quantile(t, G, MEDIAN)[0]
            sampled.append(largest(G, m, p.S1_b[i])[1])
        sampled = np.array(sampled)
        rows.append(dict(case=name, k=k, runs=runs, k_eff=seeds, largest_gap=gap, sampling_median=np.median(sampled), sampling_95=np.quantile(sampled, 0.95), share_as_large=(1 + (sampled >= gap).sum()) / (B + 1)))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=C.OUTPUT / "main" / "results")
    folder = p.parse_args().out.resolve()
    need(not folder.is_relative_to(C.ROOT / "results"), "choose a folder outside results/")
    need((folder / "conditions.csv").exists() and (folder / "contact_distance.csv").exists(), "run analyze.py first")

    def save(name, d):
        d.to_csv(folder / f"{name}.csv", index=False, float_format="%.10g")
        print(name, len(d), "rows", flush=True)

    save("late_form", late_form(pd.read_csv(folder / "conditions.csv")))
    clusters, limit = area_law()
    save("area_law_clusters", clusters)
    save("area_law_limit", limit)
    save("slope_choices", slope_choices(pd.read_csv(folder / "contact_distance.csv")))
    save("average_in_exponent", average_in_exponent())
    save("gap_sampling", gap_sampling())


if __name__ == "__main__":
    main()

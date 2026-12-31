"""python ancestor_clusters/effective_seeds.py [--out FOLDER]   -> ancestor_clusters/out/main/results/effective_seeds.csv, quantile_shift.csv

Effective numbers of independent seeds, and the shift between the extinction times of random and clustered starts at equal probability u
(Secs. II B, II D, IV A and IV B, Appendix D; Figs. 1(b), 1(c) and 4(a); Table VI). Needs the same outputs as analyze.py.

The effective number of a start is k_eff(u) = ln u / ln[1 - S1(t_u)], Eq. (4), with P(T <= t_u) = u. It uses the measured extinction times
and the survival S1 from single sites. The predictions combine b(t) and the sampled ancestor clusters, Eq. (8); no quantity is fitted to
starts of k sites. For XOR the geometric factor of OR is used."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
from analyze import size_run
from common import need
from estimators import Cell, Geometry, case

SHOWN = np.round(np.arange(0.05, 0.951, 0.05), 2)
U = np.r_[0.01, SHOWN, 0.99]  # probabilities in quantile_shift.csv
MIDDLE = slice(1, -1)  # 5% to 95%, the range of all statements about the whole distribution


def gumbel(F):
    with np.errstate(all="ignore"):
        return -np.log(-np.log(F))


def quantile(t, F, u):
    """Times at which a distribution function, known at the times t, reaches u. Between two times -ln(-ln F) is interpolated linearly. Points with
    F = 0 or 1 are not used; NaN outside the known range."""
    use = (F > 0) & (F < 1)
    x = F[use]
    if len(x) < 2:
        return np.full(len(u), np.nan)
    x, times = np.maximum.accumulate(x), t[use]
    j = np.searchsorted(x, u, side="left")  # u equal to a plateau value: its first time (below); u above it: interpolation from its last time
    a, b = np.clip(j - 1, 0, len(x) - 1), np.clip(j, 0, len(x) - 1)
    with np.errstate(all="ignore"):
        v = times[a] + (times[b] - times[a]) * (gumbel(u) - gumbel(x[a])) / (gumbel(x[b]) - gumbel(x[a]))
    v = np.where(x[b] == u, times[b], v)
    return np.where((j == len(x)) | ((j == 0) & (x[0] != u)), np.nan, v)


def exact_quantile(T, u):
    return np.quantile(T, u, method="inverted_cdf")


def exact_quantile_resampled(T, W, u):
    """Quantiles of the runs in every resample; W holds the weights of the 100 batches (run i belongs to batch i mod 100)."""
    order = np.argsort(T, kind="stable")
    x, batch = T[order], (np.arange(len(T)) % 100)[order]
    out = np.empty((len(W), len(u)))
    for row, w in zip(out, W):
        c = np.cumsum(w[batch])
        row[:] = x[np.minimum(np.searchsorted(c, u * c[-1] - 1e-9), len(x) - 1)]
    return out


def measured_quantiles(cell):
    """Quantiles of the extinction time of a start and their resamples: from the recorded times of all runs in the contact process, from the
    fraction of extinct runs at every step in the carrier model."""
    t = np.arange(cell.S.shape[1]) * cell.dt
    F, F_b = 1 - cell.S.mean(0), 1 - cell.b(cell.S)
    if C.cells().program.get(cell.name) == "contact_process":
        T = C.read_contact(C.output(cell.name))["T"]
        return exact_quantile(T, U), exact_quantile_resampled(T, cell.W, U), t, F, F_b
    return quantile(t, F, U), np.array([quantile(t, f, U) for f in F_b]), t, F, F_b


class Prediction:
    """Distribution functions predicted for clustered and random starts of one case. S1 is continued as C1 exp(-mu t) from the first time at which
    fewer than 2500 single-site runs survive, on a longer grid of times, so that late quantiles are covered."""

    def __init__(self, name, geometry_of):
        l = self.case = case(name)
        self.geometry_of = geometry_of
        few = l.alive < 2500
        few[0] = False
        cut = np.argmax(few) if few.any() else len(few)
        t = self.t = np.arange(int(np.ceil(1.6 * l.N))) * l.dt
        tail = lambda mu, C1: np.asarray(C1)[..., None] * np.exp(-np.asarray(mu)[..., None] * t[cut:])
        self.S1 = np.concatenate([l.S1[:cut], tail(l.mu, l.C1)])
        self.S1_b = np.concatenate([l.S1_b[:, :cut], tail(l.mu_b, l.C1_b)], 1)
        late, late_b = np.exp(-l.D_survival["value"]), np.exp(-l.D_survival["b"])
        self.b = np.concatenate([l.b_wide[: l.last + 1], self.S1[l.last + 1 :] * late])
        self.b_b = np.concatenate([l.b_wide_b[:, : l.last + 1], self.S1_b[:, l.last + 1 :] * late_b[:, None]], 1)

    def distributions(self, geometry, L, k):
        """P(T <= t) for the clustered start, Eq. (8); for the random start, Eq. (3) with k reduced by the sites that share an ancestor cluster; and
        for k independent sites; each with its resamples. Also the reduction factor of k at mu t = 6."""
        extend = lambda v: np.concatenate([v, np.repeat(v[..., -1:], len(self.t) - v.shape[-1], -1)], -1)
        h, h_b, _ = geometry.factor(self.geometry_of, self.case.t, L, k, 1)
        g, g_b, _ = geometry.factor(self.geometry_of, self.case.t, L, k, k, 5)
        h, h_b, g, g_b = map(extend, (h, h_b, g, g_b))
        with np.errstate(over="ignore", invalid="ignore"):
            clustered, clustered_b = np.exp(-np.exp(h) * self.b), np.exp(-np.exp(h_b) * self.b_b)
        one, one_b = np.clip(1 - self.S1, 0, 1), np.clip(1 - self.S1_b, 0, 1)
        random, random_b = one ** (k * np.exp(g)), one_b ** (k * np.exp(g_b))
        rising = lambda F: np.maximum.accumulate(F, -1)
        share = float(np.exp(np.interp(6 / self.case.mu, self.t, g)))
        return (rising(clustered), rising(clustered_b)), (rising(random), rising(random_b)), (one**k, one_b**k), share

    def log_one(self, t, S):
        """ln P(T_1 <= t) of a single site at any time t, by linear interpolation of ln S1."""
        with np.errstate(divide="ignore"):
            return np.log1p(-np.exp(np.interp(t, self.t, np.log(np.maximum(S, 1e-300)), right=np.nan)))


def largest(x, resampled):
    """Largest |x| over the probabilities where x is known, and the 95% quantile of the largest deviation of the resamples from x."""
    use = np.isfinite(x)
    return np.abs(x[use]).max(), np.nanquantile(np.abs(resampled[:, use] - x[use]).max(1), 0.95)


def starts():
    """series, case, case whose ancestor clusters are used, k, L, clustered start, random start: the pairs of starts at low density of the series number and distance."""
    for k, L in ((64, 320), (256, 640), (1024, 1280), (4096, 2560), (16384, 2560)):
        yield "number", "cp-0.15", "cp-0.15", k, L, Cell(f"C3-0.15-dilute-{k}-cluster"), Cell(f"C3-0.15-dilute-{k}-random")
    for r in ("OR", "XOR"):
        name = f"fixed-base-{r}"
        for k in (64, 256, 1024):
            yield "number", name, "fixed-base-OR", k, 640, size_run(r, 640, k, 0), size_run(r, 640, k, 1)
        for k, L in ((4096, 1280), (16384, 2560)):
            yield "number", name, "fixed-base-OR", k, L, Cell(f"P3-{name}-{L}-{k}", 0), Cell(f"P3-{name}-{L}-{k}", 1)
    for e in ("0.02", "0.04", "0.08", "0.3"):
        for k, L in ((1024, 2560), (4096, 2560), (16384, 5120)):
            yield "distance", f"cp-{e}", f"cp-{e}", k, L, Cell(f"K3-{e}-{k}-cluster"), Cell(f"K3-{e}-{k}-random")


def compare(prediction, geometry, series, name, k, L, clustered, random):
    """One row of effective_seeds.csv and the rows of quantile_shift.csv for one pair of starts."""
    p, l = prediction, prediction.case
    need(int(clustered.args["L"]) == int(random.args["L"]) == L, "lattice size of", clustered.name)
    mu, mu_b, half = l.mu, l.mu_b, np.flatnonzero(U == 0.5)[0]
    late, early = np.flatnonzero(U == 0.9)[0], np.flatnonzero(U == 0.1)[0]
    # measured: quantiles, their shift in decay times, and the shift of the mean
    tC, tC_b, t, F, F_b = measured_quantiles(clustered)
    tR, tR_b = measured_quantiles(random)[:2]
    shift, shift_b = mu * (tR - tC), mu_b[:, None] * (tR_b - tC_b)
    mean, mean_b = mu * (random.T1.mean() - clustered.T1.mean()), mu_b * (random.b(random.T1) - clustered.b(clustered.T1))
    # predicted; the clustered start only at probabilities reached after the first time at which b(t) is known
    (FC, FC_b), (FR, FR_b), (FI, _), share = p.distributions(geometry, L, k)
    pC, pR, pI = (quantile(p.t, f, U) for f in (FC, FR, FI))
    pC_b, pR_b = (np.array([quantile(p.t, f, U) for f in x]) for x in (FC_b, FR_b))
    known = U >= max(FC[l.first], np.quantile(FC_b[:, l.first], 0.995))
    pC = np.where(known, pC, np.nan)
    shift_pred, shift_pred_b = mu * (pR - pC), mu_b[:, None] * (pR_b - pC_b)
    mean_pred, mean_pred_b = mu * (l.total(1 - FR) - l.total(1 - FC)), mu_b * (l.total(1 - FR_b) - l.total(1 - FC_b))
    # departure of the shift from its mean; the same after subtracting the predicted departure; measured minus predicted shift
    deviation = largest((shift - mean)[MIDDLE], (shift_b - mean_b[:, None])[:, MIDDLE])
    shape = largest(((shift - mean) - (shift_pred - mean_pred))[MIDDLE], ((shift_b - mean_b[:, None]) - (shift_pred_b - mean_pred_b[:, None]))[:, MIDDLE])
    difference = largest((shift - shift_pred)[MIDDLE], (shift_b - shift_pred_b)[:, MIDDLE])
    effective = lambda times, S: np.log(U) / p.log_one(times, S)
    n, n_random, n_pred = effective(tC, p.S1), effective(tR, p.S1), effective(pC, p.S1)
    n_b, n_random_b, n_pred_b = (np.array([effective(x, S) for x, S in zip(times, p.S1_b)]) for times in (tC_b, tR_b, pC_b))
    constancy = largest(np.log(n / n[half])[MIDDLE], np.log(n_b / n_b[:, [half]])[:, MIDDLE])
    # P(T_C <= t) against k_eff(1/2) independent seeds at all recorded times
    m = min(len(t), len(p.t))
    with np.errstate(all="ignore"):
        one = np.where(p.S1[:m] >= 1, -np.inf, np.log1p(-np.minimum(p.S1[:m], 1 - 1e-300)))
        one_b = np.where(p.S1_b[:, :m] >= 1, -np.inf, np.log1p(-np.minimum(p.S1_b[:, :m], 1 - 1e-16)))
        gap, gap_b, gap_k = F[:m] - np.exp(n[half] * one), F_b[:, :m] - np.exp(n_b[:, [half]] * one_b), F[:m] - np.exp(k * one)
    row = dict(series=series, case=name, k=k, L=L, runs=clustered.runs, clusters_of_OR=p.geometry_of != name, mean_shift=mean, mean_shift_se=mean_b.std(), mean_shift_pred=mean_pred,
               mean_shift_pred_independent=mu * (l.total(1 - FI) - l.total(1 - FC)), shift_deviation=deviation[0], shift_deviation_95=deviation[1], shift_deviation_at=SHOWN[np.argmax(np.abs((shift - mean)[MIDDLE]))],
               shift_rise=shift[late] - shift[early], shift_rise_se=(shift_b[:, late] - shift_b[:, early]).std(), shift_rise_pred=shift_pred[late] - shift_pred[early], first_known_u=FC[l.first],
               shape_difference=shape[0], shape_difference_95=shape[1], shift_difference=difference[0], shift_difference_95=difference[1],
               k_eff=n[half], k_eff_se=n_b[:, half].std(), k_eff_pred=n_pred[half], k_eff_pred_se=n_pred_b[:, half].std(), k_eff_min=np.nanmin(n[MIDDLE]), k_eff_max=np.nanmax(n[MIDDLE]),
               ln_k_eff_deviation=constancy[0], ln_k_eff_deviation_95=constancy[1], k_over_mean_N=k * np.exp(-l.D_survival["value"]),
               random_over_k=n_random[half] / k, random_over_k_se=n_random_b[:, half].std() / k, random_over_k_pred=share,
               largest_gap=np.abs(gap).max(), largest_gap_upper=np.abs(gap).max() + np.quantile(np.abs(gap_b - gap).max(1), 0.95), largest_gap_k=np.abs(gap_k).max())
    known_se = lambda x, i: np.nanstd(x[:, i]) if np.isfinite(x[:, i]).any() else np.nan
    rows = [dict(series=series, case=name, k=k, L=L, u=u, t_C=tC[i], t_R=tR[i], shift=shift[i], shift_se=known_se(shift_b, i), shift_pred=shift_pred[i], shift_pred_se=known_se(shift_pred_b, i) if np.isfinite(shift_pred[i]) else np.nan,
                 shift_independent=mu * (pI[i] - pC[i]), gap_random=mu * (pI[i] - tR[i]), k_eff=n[i], k_eff_se=known_se(n_b, i), k_eff_pred=n_pred[i], k_eff_random=n_random[i]) for i, u in enumerate(U)]
    return row, rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=C.OUTPUT / "main" / "results")
    folder = p.parse_args().out.resolve()
    need(not folder.is_relative_to(C.ROOT / "results"), "choose a folder outside results/")
    folder.mkdir(parents=True, exist_ok=True)
    seeds, shifts, geometry, prediction = [], [], Geometry(), None
    for series, name, geometry_of, k, L, clustered, random in starts():
        if prediction is None or prediction.case is not case(name):
            prediction = Prediction(name, geometry_of)
        row, rows = compare(prediction, geometry, series, name, k, L, clustered, random)
        seeds.append(row)
        shifts += rows
        print(f"{name}, k = {k}: {row['k_eff']:.1f} independent seeds, predicted {row['k_eff_pred']:.1f}", flush=True)
    for name, rows in (("effective_seeds", seeds), ("quantile_shift", shifts)):
        pd.DataFrame(rows).to_csv(folder / f"{name}.csv", index=False, float_format="%.10g")
        print(name, len(rows), "rows", flush=True)


if __name__ == "__main__":
    main()

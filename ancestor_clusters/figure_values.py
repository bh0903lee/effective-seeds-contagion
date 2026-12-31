"""Values shown in Figs. 1, 2, 4, 6, 8 and 9.

    python ancestor_clusters/figure_values.py [--out FOLDER]   (default: ancestor_clusters/out/main/figure_values)

Needs the same outputs as analyze.py; analyze.py, effective_seeds.py and equal_times.py must have been run before. The files are listed in README.md."""
import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
from analyze import course, number_line
from common import need
from estimators import Cell, case

SHOWN = ("cp-0.15", "fixed-base-OR", "fixed-base-XOR")
SAMPLED = SHOWN[:2]


def sites():
    """Fig. 1(a): sites whose contagion is alive at mu t = 4 (contact process, epsilon = 0.15, 200 x 200 torus): the active sites of one run
    from the fully active lattice, which have this distribution by self-duality; 1024 random sites; and the disk of the 1024 sites nearest to
    a center, which only illustrates the compact start."""
    L, k, center = 200, 1024, (70, 60)
    out = subprocess.run([str(C.SNAPSHOT), str(L), "54.25", repr(0.85 * C.LAMBDA_C), "1"], capture_output=True, text=True, check=True).stdout
    alive = [tuple(map(int, x.split(","))) for x in out.split()]
    random = np.random.default_rng(11).choice(L * L, k, replace=False)
    row, column = np.mgrid[:L, :L]
    disk = np.argsort(np.hypot(row - center[0], column - center[1]).ravel())[:k]
    known = set(alive)
    rows = [dict(sites="alive", row=r, column=c, alive=1) for r, c in alive]
    for name, chosen in (("random start", random), ("cluster", disk)):
        rows += [dict(sites=name, row=int(v // L), column=int(v % L), alive=int((v // L, v % L) in known)) for v in chosen]
    return rows


def mean_overlaps():
    """Labels in Fig. 1(a): mean number of ancestor clusters met, b(t) H_A at mu t = 4 on the 200 x 200 torus, for 1024 random sites and for
    compact clusters grown breadth first on the four-neighbor lattice (overlap.cpp), not for the disk of sites()."""
    l, cell = case("cp-0.15"), "K1-cp-0.15-4"
    b = l.b_wide[int(C.arguments(cell)["times"])]
    rows = []
    for start, M in (("random", 1024), ("cluster", 1)):
        H, se = C.overlap(C.shapes(cell), 200, 1024, M, 4, 1, 6000)[1:3]
        rows.append(dict(start=start, sites=1024, mu_t=4, b=b, H=H, clusters_met=b * H, standard_error_from_H=b * se))
    return rows


def cluster_sizes(sizes):
    rows = []
    for name in SAMPLED:
        d = sizes[sizes.case == name].sort_values("N")
        at_least = np.cumsum(d.share.values[::-1])[::-1]
        rows += [dict(case=name, N=n, share=s, share_at_least=a, mean_N=(d.N * d.share).sum()) for n, s, a in zip(d.N, d.share, at_least)]
    return rows


def approach(clusters):
    rows = []
    for name in SHOWN:
        l = case(name)
        x = l.mu * l.t
        i = np.isfinite(l.b) & (l.alive > 1500) & (x > 0.6)
        v, se = np.log(l.S1[i] / l.b[i]), np.log(l.S1_b[:, i] / l.b_b[:, i]).std(0)
        rows += [dict(case=name, series="line: ln[S1(t)/b(t)]", mu_t=a, value=b, standard_error=c) for a, b, c in zip(x[i], v, se)]
        d = clusters[(clusters.case == name) & (clusters.survivors > 1000) & (clusters.mu_t < 8.2)]
        if name in SAMPLED:
            rows += [dict(case=name, series="symbol: ln E[N]", mu_t=a, value=b, standard_error=c) for a, b, c in zip(d.mu_t, d.ln_mean_N, d.ln_mean_N_se)]
    return rows


def extinction_times(seeds):
    """Fig. 1(b): fraction of runs extinct for 16384 seeds in the contact process, and the same for the effective number of independent seeds,
    Eq. (3) with k = k_eff(1/2); S1 is continued as C1 exp(-mu t) where fewer than 2500 single-site runs survive."""
    l, n = case("cp-0.15"), seeds.set_index(["case", "k"]).k_eff["cp-0.15", 16384]
    rows = []
    for start in ("cluster", "random"):
        c = Cell(f"C3-0.15-dilute-16384-{start}")
        x = l.mu * np.arange(c.S.shape[1]) * c.dt
        i = (x > 2.6) & (x < 15)
        rows += [dict(series="clustered" if start == "cluster" else start, k=16384, mu_t=a, extinct=b) for a, b in zip(x[i], 1 - c.S.mean(0)[i])]
    x, S1 = l.mu * l.t, np.where(l.alive >= 2500, l.S1, l.C1 * np.exp(-l.mu * l.t))
    i = (x > 2.6) & (x < 15)
    return rows + [dict(series="independent seeds", k=n, mu_t=a, extinct=b) for a, b in zip(x[i], (1 - S1[i]) ** n)]


def effective_numbers(seeds):
    """Fig. 1(c): symbols k_eff, lines k_eff_pred, dotted lines k/E[N] with the late value of S1/b as E[N]."""
    d = seeds[seeds.case.isin(SAMPLED)].sort_values(["case", "k"])
    return d[["case", "k", "L", "k_eff", "k_eff_se", "k_eff_pred", "k_eff_pred_se", "k_over_mean_N"]].to_dict("records")


def shift(quantiles):
    """Fig. 4(a): mu [t_R(u) - t_C(u)], measured and predicted (empty where b(t) is not known). shown: the figure has a symbol there."""
    d = quantiles[quantiles.case.isin(SAMPLED) & quantiles.k.isin((256, 16384)) & quantiles.u.between(0.04, 0.96)]
    return [dict(case=q.case, k=q.k, L=q.L, u=q.u, shift=q.shift, shift_se=q.shift_se, shift_pred=q.shift_pred, D=case(q.case).D, shown=int(round(100 * q.u)) % 10 == 5) for q in d.itertuples()]


def number(pairs):
    rows = []
    for name in SHOWN:
        l = case(name)
        rows += [dict(case=name, series="line", k=x["k"], mudT=x["mudT_pred"], y=x["y_pred"], D=l.D) for x in number_line(name, "fixed-base-OR" if name == "fixed-base-XOR" else name)]
        d = pairs[(pairs.case == name) & pairs.dilute].sort_values(["k", "L"]).groupby("k").tail(1)
        rows += [dict(case=name, series="symbol", k=q.k, L=q.L, mudT=q.mudT, mudT_se=q.mudT_se, y=q.y, y_se=q.y_se, D=l.D) for q in d.itertuples()]
    return rows


def density(pairs, sizes):
    rows = []
    for name in SAMPLED:
        d = sizes[sizes.case == name]
        N, share = d.N.values, d.share.values
        rows += [dict(case=name, series="line: D - D_rho", density_percent=100 * r, value=np.log((N * share).sum() * r / ((1 - (1 - r) ** N) * share).sum())) for r in np.geomspace(4e-4, 0.06, 50)]
        rows += [dict(case=name, series="symbol: mu(E[T_ind] - E[T_R])", density_percent=100 * q.density, L=q.L, k=q.k, value=q.gap, standard_error=q.gap_se) for q in pairs[(pairs.case == name) & (pairs.k >= 256)].itertuples()]
    return rows


def distance(contact, fits):
    offset = np.average(contact.D[:9] - 0.878 * np.log(1 / contact.eps[:9]))
    rows = [dict(series="D", epsilon=e, value=d, standard_error=s) for e, d, s in zip(contact.eps, contact.D, contact.D_se)]
    rows += [dict(series="dotted line: slope 0.878", epsilon=e, value=0.878 * np.log(1 / e) + offset) for e in (0.009, 0.17)]
    d = fits[(fits.series == "distance") | ((fits.case == "cp-0.15") & fits.dilute)].copy()
    d["epsilon"] = d.case.str[3:].astype(float)
    d = d.sort_values("L").groupby(["epsilon", "k"]).tail(1).sort_values(["k", "epsilon"])
    for k in (1024, 16384):
        rows += [dict(series="mu Delta T", k=k, epsilon=q.epsilon, value=q.mudT, standard_error=q.mudT_se, predicted=q.mudT_pred) for q in d[d.k == k].itertuples()]
    return rows


def divided(fits):
    d = pd.concat([fits[(fits.case == "fixed-base-OR") & (fits.L == 320) & (fits.k == 1024) & (fits.series == "number")], fits[fits.series == "divided"]])
    return [dict(clusters=q.M, y=q.y, y_se=q.y_se, y_predicted=1 - q.TC_pred / q.TR) for q in d.itertuples()]


def time_course(prediction):
    """Fig. 6: realized_dT at step t is the sum of Eq. (17) over the steps before t, the difference of the mean numbers of steps completed by then."""
    rows = []
    for rule in ("OR", "COIN", "XOR", "FADE"):
        c, r = (course("base", 160, rule, a) for a in (0, 1))
        nC, nR = c.n.mean(0), r.n.mean(0)
        m = min(c.S.shape[1], r.S.shape[1])
        realized = np.cumsum(r.S.mean(0)[:m] - c.S.mean(0)[:m])
        rows += [dict(series="line", rule=rule, step=t, ln_nR_over_nC=np.log(nR[t] / nC[t]) if t < 180 else None, realized_dT=realized[t - 1]) for t in range(1, m)]
    rows += [dict(series="square: predicted", rule="OR", step=q.t, ln_nR_over_nC=q.predicted, standard_error=q.predicted_se) for q in prediction.itertuples()]
    return rows


def oriented(pairs):
    """Fig. 8(c): every contrast 100 (y_a/y_b - 1) with a and b ordered so that the measured one is positive."""
    turn = lambda v: 100 * (1 / (1 + v / 100) - 1)
    return [dict(setting=q.setting, a=q.a if q.measured > 0 else q.b, b=q.b if q.measured > 0 else q.a, predicted=q.predicted if q.measured > 0 else turn(q.predicted), measured=q.measured if q.measured > 0 else turn(q.measured),
                 with_XOR=int("XOR" in (q.a, q.b))) for q in pairs.itertuples()]


def equal_times(d):
    """Fig. 9: ratios to Eq. (18) and Eq. (8) at the times selected for the extinct fractions 0.1, 0.5 and 0.9 (column u; the fraction measured in
    these runs is the column extinct of equal_times.csv)."""
    return [dict(model=q.model, k=q.k, u=q.u, activity_ratio=q.activity_ratio, activity_ratio_se=q.activity_ratio * q.ln_activity_ratio_se, exponent_ratio=q.exponent_ratio, exponent_ratio_se=q.exponent_ratio_se)
            for q in d[d.u.isin([0.1, 0.5, 0.9])].itertuples()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=C.OUTPUT / "main" / "figure_values")
    folder = p.parse_args().out.resolve()
    need(not folder.is_relative_to(C.ROOT / "results"), "choose a folder outside results/")
    folder.mkdir(parents=True, exist_ok=True)
    get = lambda name: pd.read_csv(C.OUTPUT / "main" / "results" / f"{name}.csv")
    pairs, sizes, fits, rules, seeds = get("pairs"), get("ancestor_sizes"), get("no_fit"), get("rules_no_cluster"), get("effective_seeds")
    files = {
        "fig1a_sites": sites(),
        "fig1a_mean_overlaps": mean_overlaps(),
        "fig1b_extinction_times": extinction_times(seeds),
        "fig1c_effective_seeds": effective_numbers(seeds),
        "fig2a_cluster_sizes": cluster_sizes(sizes),
        "fig2b_approach_to_D": approach(get("ancestor_clusters")),
        "fig4a_shift": shift(get("quantile_shift")),
        "fig4bc_number_of_sites": number(pairs),
        "fig4d_density": density(pairs, sizes),
        "fig4e_distance": distance(get("contact_distance"), fits),
        "fig4f_divided_clusters": divided(fits),
        "fig6_time_course": time_course(get("early_identity")),
        "fig8ab_rules": [dict(setting=q.setting, rule=q.rule, D=q.D, D_se=q.D_se, y_percent=100 * q.y, y_predicted_percent=100 * q.y_pred, y_predicted_se_percent=100 * q.y_pred_se) for q in rules.itertuples()],
        "fig8c_pairs_of_rules": oriented(get("rule_pairs")),
        "fig9_equal_times": equal_times(get("equal_times")),
    }
    for name, rows in files.items():
        pd.DataFrame(rows).to_csv(folder / f"{name}.csv", index=False, float_format="%.10g")
        print(name, len(rows), "rows", flush=True)


if __name__ == "__main__":
    main()

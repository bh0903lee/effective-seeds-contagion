"""python ancestor_clusters/analyze.py [--out FOLDER]   -> ancestor_clusters/out/main/results/*.csv

Needs the outputs of ancestor_clusters/run.py main, the arrays of groups M, S and G of timing_scope/ and of group D of calibrated_equal/, and the
extinction times of LOSS at matched extinction time in raw/main/ (see README.md). TIMING_OUTPUT_DIR, CALIBRATED_OUTPUT_DIR,
ANCESTOR_OUTPUT_DIR and MAIN_OUTPUT_DIR name other folders."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
from common import RULES, SETTINGS, need
from estimators import B, CALIBRATED, TIMING, Cell, Geometry, MainCell, OtherCell, beta, case, late_window, pad, pair, resampling

SLOPE = 0.878  # 2 nu_perp - beta_DP of directed percolation in two dimensions, as quoted in Sec. II of the paper with its source
CASES = [*(f"fixed-base-{r}" for r in ("OR", "XOR")), *(f"match-{s}-{r}" for s in SETTINGS for r in (*RULES, "LOSS")), *(f"eps{e}-base-OR" for e in ("0.08", "0.10", "0.20", "0.30")), "cp-0.15"]
SIZES = [(L, k) for L in (160, 320, 640) for k in (64, 256, 1024)]
LARGE = [(640, 4096), (1280, 4096), (1280, 16384), (2560, 16384)]
CONTACT = [(f"C3-0.15-{kind}-{k}", k) for k in (64, 256, 1024, 4096, 16384) for kind in ("dense", "dilute")]


def course(setting, L, rule, start, b=None):
    """Time-course run at matched extinction time (group M, or group D for the rules calibrated in addition)."""
    folder, group = (TIMING, "M") if rule in ("OR", "XOR", "COIN", "FADE") else (CALIBRATED, "D")
    return OtherCell(folder / group, f"{group}-{setting}-{L}-{rule}", start, b, 0.004)


def size_run(rule, L, k, start):
    return OtherCell(TIMING / "S", f"S-{L}-{k}-{'XORfix' if rule == 'XOR' else rule}", start, beta(f"fixed-base-{rule}"))


def largest_z(a, b, use):
    """Largest |z| over the selected times between two batch-wise estimates of the same function."""
    se = np.maximum(np.hypot(a.std(0, ddof=1), b.std(0, ddof=1)) / 10, 1e-300)
    return np.abs((a.mean(0) - b.mean(0)) / se)[use].max()


def laws_and_clusters():
    """laws: mu, C1 and D of every case; area_law: b(t) from lattices of different size; ancestor_clusters, ancestor_sizes: size N of the sampled
    ancestor clusters; checks: duality. Returns also D_rho as a function of the density."""
    laws, lattices, clusters, sizes, checks, D_rho = [], [], [], [], [], {}

    def add_sizes(name, l, histogram, times, dt, W):
        x, count = np.arange(histogram.shape[2]), histogram.sum((0, 2))
        late = [i for i in range(len(times)) if times[i] * dt * l.mu >= 5 and count[i] >= 2500]
        shown = late[0] if late else None
        for i in range(len(times)):
            if count[i] < 100:
                continue
            h = histogram[:, i]
            hb = W @ h
            mean = lambda w, h=h, n=count[i]: np.log((h.sum(0) @ w) / n)
            mean_b = lambda w, hb=hb: np.log((hb @ w) / hb.sum(1))
            hit = lambda rho: (1 - (1 - rho) ** x) / rho
            clusters.append(dict(case=name, mu_t=times[i] * dt * l.mu, survivors=int(count[i]), representative=i == shown, ln_mean_N=mean(x), ln_mean_N_se=mean_b(x).std(),
                                 D_1percent=mean(hit(0.01)), D_1percent_se=mean_b(hit(0.01)).std(), last_bin=int(h[:, -1].sum())))
            if i == shown:
                D_rho[name] = lambda rho, mean=mean, mean_b=mean_b, hit=hit: (mean(hit(rho)), mean_b(hit(rho)))
                sizes.extend(dict(case=name, N=int(n), share=h.sum(0)[n] / count[i]) for n in np.flatnonzero(h.sum(0)))

    for name in CASES:
        l = case(name)
        laws.append(dict(case=name, mu=l.mu, mu_se=l.mu_b.std(), mu_n=l.mu_n, mu_n_se=l.mu_n_b.std(), C1=l.C1, C1_se=l.C1_b.std(), D=l.D, D_se=l.D_number["se"], D_drift=l.D_number["drift"],
                         D_drift_se=l.D_number["drift_se"], DS=l.D_survival["value"], DS_se=l.D_survival["se"], DS_drift=l.D_survival["drift"], DS_drift_se=l.D_survival["drift_se"],
                         ln_m=l.ln_m["value"], ln_m_se=l.ln_m["se"], mu_t_from=l.mu * l.t[l.window[0]], mu_t_to=l.mu * l.t[l.window[-1]], window_ok=l.window_ok))
        lattices += [dict(case=name, **o) for o in l.lattices]
        big = l.full[-1]
        if name == "cp-0.15":
            m = min(l.N, big.n.shape[1])
            use = l.alive[:m] > 1000
            use[0] = False
            checks.append(dict(check="contact process: survival = density of the fully active start", case=name, value=largest_z(l.one.S[:, :m], big.n[:, :m] / l.V, use), unit="largest |z|"))
            add_sizes(name, l, l.one.histogram, l.one.times, l.dt, l.one.W)
        elif name.endswith(("-OR", "-LOSS")) and name[:3] != "eps":
            d = C.read_dual(C.output(f"P1d-{name}"))
            runs, m = d["runs"] // 100, min(d["alive"].shape[1], l.N)
            use = d["alive"][:, :m].sum(0) > 1000
            use[0] = False
            checks.append(dict(check="dual: survival = density of the fully active start", case=name, value=largest_z(d["alive"][:, :m] / runs, pad(big.n, m) / l.V, use), unit="largest |z|"))
            checks.append(dict(check="dual: mean number = one-site mean number", case=name, value=largest_z(d["n"][:, :m] / runs, pad(l.one.n, m), use), unit="largest |z|"))
            add_sizes(name, l, d["histogram"], d["times"], 1.0, resampling("dual" + name))
    return dict(laws=laws, area_law=lattices, ancestor_clusters=clusters, ancestor_sizes=sizes, checks=checks), D_rho


def fixed_pairs(D_rho):
    """Clustered and random starts at the fixed parameters of Fig. 4 (OR and XOR in base, contact process at epsilon = 0.15)."""
    rows = []

    def add(name, L, k, clustered, random, source):
        l = case(name)
        q, b = pair(clustered, random, l)
        T, Tb = l.independent(k)
        rho = k / L**2
        gap, gap_b = l.mu * (T - q["TR"]), l.mu_b * (Tb - b["TR"])
        x = dict(case=name, L=L, k=k, density=rho, dilute=rho <= 0.00251, source=source, **q, T_ind=T, T_ind_se=Tb.std(), gap=gap, gap_se=gap_b.std(), gap_percent=100 * (T / q["TR"] - 1), D=l.D)
        if name in D_rho:
            (v, vb), (u, ub) = D_rho[name](rho), D_rho[name](1e-9)
            x.update(D_rho=v, D_rho_se=vb.std(), gap_predicted=u - v, gap_predicted_se=(ub - vb).std())
        else:
            x.update(D_rho=np.nan, D_rho_se=np.nan, gap_predicted=np.nan, gap_predicted_se=np.nan)
        rows.append((x, b))

    for r in ("OR", "XOR"):
        name = f"fixed-base-{r}"
        for L, k in SIZES:
            add(name, L, k, size_run(r, L, k, 0), size_run(r, L, k, 1), "timing_scope")
        for L, k in LARGE:
            add(name, L, k, Cell(f"P3-{name}-{L}-{k}", 0), Cell(f"P3-{name}-{L}-{k}", 1), "ancestor_clusters")
    for cell, k in CONTACT:
        add("cp-0.15", C.arguments(f"{cell}-random")["L"], k, Cell(f"{cell}-cluster"), Cell(f"{cell}-random"), "ancestor_clusters")
    return rows


def divided_run(M):
    b = beta("fixed-base-OR")
    return [size_run("OR", 320, 1024, a) if M == 1 else OtherCell(TIMING / "G", f"G-{M}-OR", a, b) for a in (0, 1)]


def conditions():
    """The seven rules at matched extinction time: D, mu, C1, extinction times, placement effect and late deficit."""
    rows = []
    for s in SETTINGS:
        for r in RULES:
            name = f"match-{s}-{r}"
            l = case(name)
            a, q = (pair(course(s, L, r, 0, beta(name)), course(s, L, r, 1, beta(name)), l)[0] for L in (160, 320))
            rows.append(dict(setting=s, rule=r, D=l.D, D_se=l.D_number["se"], DS=l.D_survival["value"], C1=l.C1, mu=l.mu, y_160=a["y"], y_320=q["y"], y_320_se=q["y_se"], Lam_320=q["Lam"], TR_320=q["TR"],
                             T_ind=l.independent(1024)[0]))
    return rows


def distances():
    """contact_distance: D of the contact process from single sites alone; distance_fits: its growth with ln(1/epsilon); contact_other_distances."""
    rows, fits, far = [], [], []
    for name in C.cells().query("group == 'C1'").cell:
        c = Cell(name)
        S, n, Sb, nb = c.S.mean(0), c.n.mean(0), c.b(c.S), c.b(c.n)
        alive, t = S * c.runs, np.arange(len(S)) * c.dt
        i = np.flatnonzero(alive >= 2500)
        w, ok, mu, constant = late_window(t, S, alive, i[len(i) // 2 :])
        y, yb, h = np.log(n[w] / S[w]), np.log(nb[:, w] / np.maximum(Sb[:, w], 1e-300)), len(w) // 2
        mean = lambda z, j: np.average(z[..., j], axis=-1, weights=alive[w][j])
        first, second, every = slice(None, h), slice(h, None), slice(None)
        drift, drift_se = mean(y, second) - mean(y, first), (mean(yb, second) - mean(yb, first)).std()
        rows.append(dict(eps=float(name[3:]), mu=mu, C1=np.exp(constant), D=mean(y, every), D_se=mean(yb, every).std(), drift=drift, drift_se=drift_se, mu_t_from=mu * t[w[0]], mu_t_to=mu * t[w[-1]], window_ok=ok,
                         flat=ok and abs(drift) <= max(0.02, 3 * drift_se), L=c.args["L"]))
    g = [r for r in rows if r["flat"] and r["eps"] <= 0.15]
    need(len(g) >= 4, "too few distances for the fits")
    eps = np.array([r["eps"] for r in g])
    x, one, D, ln_mu = np.log(1 / eps), np.ones(len(g)), np.array([r["D"] for r in g]), np.log([r["mu"] for r in g])
    error = np.array([max(r["D_se"], abs(r["drift"]) / 2, 0.003) for r in g])

    def least_squares(columns, y, se):
        A = np.c_[tuple(columns)] / se[:, None]
        covariance = np.linalg.inv(A.T @ A)
        b = covariance @ A.T @ (y / se)
        return dict(slope=b[0], slope_se=covariance[0, 0] ** 0.5, chi2=((A @ b - y / se) ** 2).sum())

    for terms, columns in (("ln(1/eps)", [x, one]), ("ln(1/eps) and eps", [x, one, eps])):
        fits.append(dict(quantity="D", terms=terms, points=len(g), **least_squares(columns, D, error), expected=SLOPE))
        fits.append(dict(quantity="ln mu", terms=terms, points=len(g), **least_squares(columns, ln_mu, np.full(len(g), 0.003)), expected=-1.295))
    for a, b in zip(g, g[1:]):
        step = np.log(b["eps"] / a["eps"])
        fits.append(dict(quantity="D", terms=f"local {a['eps']}-{b['eps']}", points=2, slope=(a["D"] - b["D"]) / step, slope_se=np.hypot(a["D_se"], b["D_se"]) / step, chi2=0, expected=SLOPE))
    for e in (0.08, 0.30):
        r = next(r for r in rows if r["eps"] == e)
        l = type("Rate", (), dict(mu=r["mu"], mu_b=np.full(B, r["mu"])))
        for k in (256, 1024):
            q, _ = pair(Cell(f"C3-{e}-dilute-{k}-cluster"), Cell(f"C3-{e}-dilute-{k}-random"), l)
            far.append(dict(eps=e, k=k, **q, D=r["D"]))
    return dict(contact_distance=rows, distance_fits=fits, contact_other_distances=far)


def no_fit():
    """Predictions from b(t) and the full geometric factor of the sampled ancestor clusters, without a fitted constant (Table VIII, Fig. 4)."""
    rows, geometry = [], Geometry()

    def add(series, name, L, k, M, clustered, random, dilute):
        l = case(name)
        h, hb, at = geometry.factor(name, l.t, L, k, M)
        g, gb, _ = geometry.factor(name, l.t, L, k, k, 5)
        with np.errstate(invalid="ignore"):
            TR = l.total(1 - (1 - l.S1) ** (k * np.exp(g)))  # random start: k independent sites, reduced by those that share a cluster
        (TC, TCb), (T, Tb) = l.predicted(h, hb), l.independent(k)
        cb, rb, mC, mR = clustered.b(clustered.T1), random.b(random.T1), clustered.T1.mean(), random.T1.mean()
        ref, ref_b = (T, Tb) if dilute else (mR, rb)
        early = np.exp(h[l.first]) * l.b_wide[l.first]
        measured, predicted = l.mu * (mR - mC), l.mu * (ref - TC)
        rows.append(dict(series=series, case=name, L=L, k=k, M=M, dilute=dilute, H_over_k=np.exp(at[5]) / k, TC=mC, TC_pred=TC, mudT=measured, mudT_se=(l.mu_b * (rb - cb)).std(),
                         mudT_pred=predicted, diff=measured - predicted, diff_se=(l.mu_b * (rb - cb) - l.mu_b * (ref_b - TCb)).std(), diff_TC_only=l.mu * (TC - mC), TR_pred=TR, diff_TR=l.mu * (mR - TR),
                         mudT_both=l.mu * (TR - TC), diff_both=measured - l.mu * (TR - TC), y_both=1 - TC / TR, ref="independent" if dilute else "measured", forced=l.mu * l.t[l.first] * np.exp(-early),
                         y=1 - mC / mR, y_se=(1 - cb / rb).std(), y_pred=1 - TC / ref, D=l.D, mu=l.mu, early=early, TR=mR, T_ind=T))

    for e in ("0.02", "0.04", "0.08", "0.3"):
        for L, k in ((2560, 1024), (2560, 4096), (5120, 16384)):
            add("distance", f"cp-{e}", L, k, 1, Cell(f"K3-{e}-{k}-cluster"), Cell(f"K3-{e}-{k}-random"), True)
        for k in (256, 1024) if e in ("0.08", "0.3") else ():
            cell = f"C3-{e}-dilute-{k}"
            add("distance", f"cp-{e}", C.arguments(f"{cell}-cluster")["L"], k, 1, Cell(f"{cell}-cluster"), Cell(f"{cell}-random"), True)
    for k in (64, 256, 1024, 4096, 16384):
        for kind in ("dilute", "dense"):
            cell = f"C3-0.15-{kind}-{k}"
            L = C.arguments(f"{cell}-cluster")["L"]
            add("number", "cp-0.15", L, k, 1, Cell(f"{cell}-cluster"), Cell(f"{cell}-random"), k / L**2 <= 0.0026)
    name = "fixed-base-OR"
    for L, k in SIZES:
        add("number", name, L, k, 1, size_run("OR", L, k, 0), size_run("OR", L, k, 1), k / L**2 <= 0.0026)
    for L, k in LARGE:
        add("number", name, L, k, 1, Cell(f"P3-{name}-{L}-{k}", 0), Cell(f"P3-{name}-{L}-{k}", 1), k / L**2 <= 0.0026)
    for M in (4, 16, 64, 256):
        add("divided", name, 320, 1024, M, *divided_run(M), False)
    for s in SETTINGS:
        for r in ("OR", "LOSS"):
            for L, k in ((160, 256), (320, 1024)):
                runs = [course(s, L, "OR", a) for a in (0, 1)] if r == "OR" else [MainCell(s, L, a) for a in "CR"]
                # single sites, full lattices and ancestor clusters at the adoption probability of the measured runs
                add("conditions", f"match{160 if L == 160 else ''}-{s}-{r}", L, k, 1, *runs, False)
    return rows


ORDER = ("OR", "FADEd", "COIN", "COINd", "XOR", "COINt", "FADE")


def rules(measured):
    """rules_no_cluster: y of the seven rules at L = 320, k = 1024 from b(t) of each rule, the geometric factor of OR in the same setting and the
    measured E[T_R]; no clustered run enters (Fig. 8). rule_pairs: contrasts 100 (y_a/y_b - 1) of all pairs of rules within a setting."""
    rows, pairs, geometry = [], [], Geometry()
    m = pd.DataFrame(measured).set_index(["setting", "rule"])
    contrast = lambda y, a, b: 100 * (y[a] / y[b] - 1)
    for s in SETTINGS:
        reference = case(f"match-{s}-OR")
        h, hb, _ = geometry.factor(f"match-{s}-OR", reference.t, 320, 1024, 1)
        tau = np.mean([m.TR_320[s, r] for r in ORDER])
        y, yb, common, D = {}, {}, {}, {}
        for r in ORDER:
            l = case(f"match-{s}-{r}")
            TC, TCb = l.predicted(np.interp(l.t, reference.t, h), np.array([np.interp(l.t, reference.t, v) for v in hb]))
            y[r], yb[r], common[r] = 1 - TC / m.TR_320[s, r], 1 - TCb / m.TR_320[s, r], 1 - TC / tau
            D[r] = l.D, l.D_b, l.D_survival["value"], l.D_survival["b"]
            rows.append(dict(setting=s, rule=r, D=l.D, D_se=l.D_number["se"], D_drift=l.D_number["drift"], D_survival=l.D_survival["value"], y=m.y_320[s, r], y_160=m.y_160[s, r], y_pred=y[r], y_pred_se=yb[r].std()))
        for x in rows[-len(ORDER) :]:
            r = x["rule"]
            if r != "XOR":
                x.update(contrast=contrast(m.y_320[s], "XOR", r), contrast_pred=contrast(y, "XOR", r), contrast_pred_se=contrast(yb, "XOR", r).std(), contrast_common_tau=contrast(common, "XOR", r),
                         contrast_160=contrast(m.y_160[s], "XOR", r), dD=D["XOR"][0] - D[r][0], dD_se=(D["XOR"][1] - D[r][1]).std(), dDS=D["XOR"][2] - D[r][2], dDS_se=(D["XOR"][3] - D[r][3]).std())
        for i, b in enumerate(ORDER):
            for a in ORDER[i + 1 :]:
                q, p = contrast(m.y_320[s], a, b), contrast(y, a, b)
                pairs.append(dict(setting=s, a=a, b=b, measured=q, predicted=p, dD=D[a][0] - D[b][0], error=p - q))
    return dict(rules_no_cluster=rows, rule_pairs=pairs)


SETS = 1_000_000  # dual sets used at each time


def early_identity():
    """ln(n_R/n_C) = ln(H_R/H_C), Eq. (18), at 12 times for OR, base, L = 160, k = 256 (Fig. 6(a)).
    H_R and H_C are evaluated on the same dual sets, so that the error of their log ratio comes from the paired values."""
    rows, clustered, random = [], course("base", 160, "OR", 0), course("base", 160, "OR", 1)
    for cell in C.cells().query("group == 'K4'").cell:
        t = int(C.arguments(cell)["times"])
        c, r = (C.overlaps(C.shapes(cell), 160, 256, M, 8, 5 + M, SETS) for M in (1, 256))
        need(len(c) == len(r) == SETS, "too few dual sets:", cell)
        measured = np.log(random.n.mean(0)[t] / clustered.n.mean(0)[t])
        se = np.log(random.b(random.n)[:, t] / clustered.b(clustered.n)[:, t]).std()
        predicted, predicted_se = np.log(r.mean() / c.mean()), np.std(r / r.mean() - c / c.mean(), ddof=1) / SETS**0.5
        rows.append(dict(t=t, measured=measured, measured_se=se, predicted=predicted, predicted_se=predicted_se, z=(measured - predicted) / np.hypot(se, predicted_se)))
    return rows


NUMBERS = (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)


def number_line(name, geometry_of):
    """Predicted mu Delta T and y against the number of sites at low density (L = 2560); lines of Figs. 4(b) and 4(c)."""
    l, g, geometry, rows = case(name), case(geometry_of), Geometry(), []
    for k in NUMBERS:
        h = np.interp(l.t, g.t, geometry.factor(geometry_of, g.t, 2560, k, 1)[0])
        TC, T = l.total(1 - np.exp(-np.exp(h) * l.b_wide)), l.independent(k)[0]
        rows.append(dict(k=k, mudT_pred=l.mu * (T - TC), y_pred=1 - TC / T))
    return rows


def xor_size(pairs):
    """XOR with the geometric factor of OR, and the measured values on the most dilute lattice."""
    m = {}
    for q, _ in sorted(pairs, key=lambda x: x[0]["L"]):
        if q["case"] == "fixed-base-XOR" and q["dilute"]:
            m[q["k"]] = dict(mudT=q["mudT"], y=q["y"])
    return [dict(x, **m.get(x["k"], dict(mudT=np.nan, y=np.nan))) for x in number_line("fixed-base-XOR", "fixed-base-OR")]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=C.OUTPUT / "main" / "results")
    folder = p.parse_args().out.resolve()
    need(not folder.is_relative_to(C.ROOT / "results"), "choose a folder outside results/")
    folder.mkdir(parents=True, exist_ok=True)

    def save(tables):
        for name, rows in tables.items():
            pd.DataFrame(rows).to_csv(folder / f"{name}.csv", index=False, float_format="%.10g")
            print(name, len(rows), "rows", flush=True)

    tables, D_rho = laws_and_clusters()
    save(tables)
    pairs = fixed_pairs(D_rho)
    save(dict(pairs=[q for q, _ in pairs], xor_size=xor_size(pairs)))
    measured = conditions()
    save(dict(conditions=measured))
    save(distances())
    save(dict(no_fit=no_fit(), early_identity=early_identity()))
    save(rules(measured))


if __name__ == "__main__":
    main()

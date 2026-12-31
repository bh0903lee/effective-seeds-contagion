"""Numbers quoted in the paper, computed from the configuration, the stored data and the result files, with their place in the paper.
check_results.py compares them with results/numbers_in_text.csv and, with --out, writes them to another folder.

The list covers the main text (Secs. I-VIII, the captions of Figs. 1-9), all entries of Table V, and a selection of the numbers of the
appendices and of the Supplemental Material ("Suppl."); it does not hold every number of these two. The values of the other tables and of
the figures are in the files listed in README.md. The main comparison and the discounting rules are recomputed from data/; the numbers of the
other simulations are read from results/timing_scope/, results/calibrated_equal/, results/ancestor_clusters/ and results/equal_perimeter/.

Columns: number (short name), place (section, figure or table of the paper), statement, value (as printed; ranges as low-high), source
(files and columns), calculation. Where the paper prints a rounder or a spelled-out form, the statement says so."""
import functools
import json

import numpy as np
import pandas as pd

import cells as D
import discount_experiment as X
import estimators as E
import main_experiment as M
from common import CONFIG, MAIN_RULES, RESULTS, SETTINGS, SIZES, initial_sites, need, walk

C, DC = CONFIG["main"], CONFIG["discount"]
PLACES = [(s, L) for s in SETTINGS for L in SIZES]
COURSE_RULES = ["OR", "COIN", "XOR", "FADE"]
CALIBRATED = ["FADE_delta", "COIN_delta", "FADE", "COIN_tot"]
CONFIGURATION = "config/experiments.json"
T, TS, CE = "results/summaries/", "results/timing_scope/", "results/calibrated_equal/"

big = lambda n: f"{n:,}"
span = lambda v, d=0: f"{min(v):.{d}f}-{max(v):.{d}f}"
one = lambda v, d=0: next(iter(s)) if len(s := {f"{x:.{d}f}" for x in v}) == 1 else "not a single value: " + ", ".join(sorted(s))


@functools.lru_cache(None)
def table(folder, name):
    return pd.read_csv(RESULTS / folder / name, low_memory=False)


def course_cells():
    return table("timing_scope", "cells.csv").set_index("cell")


def series(cell):
    d = table("timing_scope", "series.csv.gz")
    return d[d.cell == cell].set_index("t")


def rows(folder, name, **where):
    d = table(folder, name)
    for k, v in where.items():
        d = d[d[k] == v]
    need(len(d), "no rows", name, where)
    return d


def main_contrast(a, b):
    return [M.contrast_time(s, a, b, L) for s, L in PLACES]


def discount_contrast(a, b):
    return [X.contrast(s, a, b, L) for s, L in PLACES]


def window_start(setting, L):
    return int(np.ceil(0.4 * D.main_target(setting, L)))


def growth_gap(step):
    """Largest relative difference between the adoptions per active site of the two starts at the given step (twice the step in slow)."""
    out = []
    for s, L in PLACES:
        for r in COURSE_RULES:
            d = series(f"M-{s}-{L}-{r}").loc[step * (2 if s == "slow" else 1)]
            out.append(abs((d.new_C / d.n_C) / (d.new_R / d.n_R) - 1))
    return 100 * max(out)


def realized_when_settled():
    """Largest part of the difference in mean extinction time realized at the step from which the log ratio is settled, percent."""
    common, c, out = table("timing_scope", "M_prediction_common.csv").set_index(["setting", "L"]), course_cells(), []
    for s, L in PLACES:
        for r in COURSE_RULES:
            k = f"M-{s}-{L}-{r}"
            out.append(100 * series(k).dT_so_far[int(common.t_amp_common_window_steps[s, L])] / c.dT_steps[k])
    return max(out)


def switch_position(steps, quantity="lB"):
    """Share of the distance covered after a switch between OR and XOR at the given step (base, slow), both directions."""
    d = rows("timing_scope", "W_position.csv", kind="primary", quantity=quantity)
    return [float(d[(d.setting == s) & (d["first"] == a) & (d.step == t)].position.iloc[0]) for s, t in zip(("base", "slow"), steps) for a in ("OR", "XOR")]


def graph_y(graph):
    """Placement effect on a type of graph: the torus from its pooled runs, an altered graph as the mean over its 20 realizations (Fig. 5(c))."""
    d = table("timing_scope", "N_types.csv").set_index(["graph", "rule"])
    return d.y_pooled if graph == "torus" else d.y_graph_mean


def inside_range_of_or():
    """Points of the other rules at the eight distances whose beta lies within the range covered by OR in the same condition:
    (number of points, number of them below the straight-line interpolation of y of OR in beta)."""
    inside = below = 0
    for s, L in PLACES:
        g = sorted((v["beta"], v["y"]) for v in M.grid(s, "OR", L).values())
        b, y = np.array(g).T
        for r in MAIN_RULES:
            for v in M.grid(s, r, L).values():
                if r != "OR" and b[0] <= v["beta"] <= b[-1]:
                    inside += 1
                    below += bool(v["y"] < np.interp(v["beta"], b, y))
    return inside, below


RESOLVED = ("beyond the final value", "short of the final value")


def resolved(pairs, time):
    """Comparisons at a fixed time whose departure from the final value is resolved; every row must be complete and classified."""
    d = table("calibrated_equal", "D_fixed_times.csv")
    d = d[d.pair.isin([f"XOR-{p}" for p in pairs]) & (d.time == time)]
    need(len(d) == len(pairs) * len(PLACES) and (d.status == "complete").all() and d.classification.isin((*RESOLVED, "not detected")).all() and np.isfinite(d[["low", "high"]]).all().all(),
         "rows of D_fixed_times", pairs, time)
    return int(d.classification.isin(RESOLVED).sum())


def includes_zero(intervals):
    """Number of intervals (estimate, lower end, upper end) that include zero; an end at zero counts as included."""
    need(all(np.isfinite(v[1]) and np.isfinite(v[2]) and v[1] <= v[2] for v in intervals), "interval ends")
    return sum(v[1] <= 0 <= v[2] for v in intervals)


def fixed_time(pairs, time, column="share"):
    d = table("calibrated_equal", "D_fixed_times.csv")
    return d[d.pair.isin([f"XOR-{p}" for p in pairs]) & (d.time == time)][column]


def ancestor_entries():
    """Numbers from results/ancestor_clusters/ (Secs. I-VI, Appendices A and D). Values that the paper bounds are given with one digit more."""
    get = lambda name: table("ancestor_clusters", f"{name}.csv")
    AC = "results/ancestor_clusters/"
    laws, sizes, pairs, fits, contact = get("laws").set_index("case"), get("ancestor_clusters"), get("pairs"), get("no_fit"), get("contact_distance").set_index("eps")
    shown = sizes[sizes.representative].set_index("case")
    number = fits[(fits.series == "number") & fits.dilute]
    size = number[number.case == "fixed-base-OR"].sort_values(["k", "L"]).groupby("k").tail(1).set_index("k")
    distance = fits[(fits.series == "distance") | ((fits.case == "cp-0.15") & fits.dilute)].copy()
    distance["eps"] = distance.case.str[3:].astype(float)
    distance = distance.sort_values("L").groupby(["eps", "k"]).tail(1).set_index(["eps", "k"])
    large = fits[(fits.k >= 256) & (fits.series != "divided")]
    matched, divided = fits[fits.series == "conditions"], fits[fits.series == "divided"]
    xor, identity = get("xor_size").dropna(), get("early_identity")
    fit = get("distance_fits").set_index(["quantity", "terms"])
    rules, rule_pairs = get("rules_no_cluster"), get("rule_pairs")
    contrasts, low = rules.dropna(), 100 * (1 - rules.y_pred / rules.y)
    wrong = rule_pairs[np.sign(rule_pairs.measured) != np.sign(rule_pairs.predicted)]
    with_xor = (rule_pairs.a == "XOR") | (rule_pairs.b == "XOR")
    rms = lambda v: float((v**2).mean() ** 0.5)
    loss = [laws.D[f"match-{s}-OR"] - laws.D[f"match-{s}-LOSS"] for s in SETTINGS]
    dense = pairs[(pairs.case == "fixed-base-OR") & (pairs.density > 0.03) & (pairs.k >= 256)]
    lattices = get("area_law")
    met = pd.read_csv(RESULTS / "figure_values" / "fig1a_mean_overlaps.csv").set_index("start").clusters_met
    calibration = get("calibration_error")
    equal, tail, gap = get("equal_times"), get("survival_tail"), get("gap_sampling").set_index("case")
    late, area, limit = get("late_form"), get("area_law_clusters").set_index(["case", "k"]).ratio, get("area_law_limit").set_index(["case", "smallest_k"])
    choices, average = get("slope_choices"), get("average_in_exponent")
    right = lambda column: int((np.sign(late[column]) == np.sign(late.measured)).sum())
    extinct = lambda k, column="difference": equal[k(equal.k)][column].abs().max()
    et, plus_minus = AC + "equal_times.csv: ", lambda q: f"{q.limit:.2f}, {q.limit_se:.2f}"
    seeds = get("effective_seeds")
    seeds = seeds[seeds.series == "number"].set_index(["case", "k"])
    largest, shown_seeds = seeds.xs(16384, level="k"), seeds.loc[["cp-0.15", "fixed-base-OR"]]
    departure = np.exp(seeds.ln_k_eff_deviation)
    third = lambda v: f"{float(f'{v:.3g}'):.0f}"
    es, qs = AC + "effective_seeds.csv: ", AC + "quantile_shift.csv: "
    both = lambda column, digits: f"{column['cp-0.15']:.{digits}f}, {column['fixed-base-OR']:.{digits}f}"
    nf, rp, rn = AC + "no_fit.csv: ", AC + "rule_pairs.csv: ", AC + "rules_no_cluster.csv: "
    dilute = "contact process and OR, density at most 0.25%"
    return [
        ("clusters_met_random", "Fig. 1(a)", "mean number of ancestor clusters met by 1024 random sites at mu t = 4", f"{met['random']:.1f}", "results/figure_values/fig1a_mean_overlaps.csv", "b(t) H_A"),
        ("clusters_met_cluster", "Fig. 1(a)", "the same for a compact cluster of 1024 sites", f"{met['cluster']:.1f}", "results/figure_values/fig1a_mean_overlaps.csv", "b(t) H_A"),
        ("k_eff_contact", "abstract, I, IV A, Fig. 1 caption", "effective number of independent seeds of 16384 clustered seeds at the median extinction time, contact process, three digits", third(largest.k_eff["cp-0.15"]), es + "k_eff", "ln(1/2)/ln[1 - S1(t)] at the median t of T_C"),
        ("k_eff_contact_predicted", "IV A", "the same, predicted", third(largest.k_eff_pred["cp-0.15"]), es + "k_eff_pred", "value"),
        ("k_eff_or", "IV A", "effective number of independent seeds of 16384 clustered seeds, OR, three digits", third(largest.k_eff["fixed-base-OR"]), es + "k_eff", "value"),
        ("k_eff_or_predicted", "IV A", "the same, predicted", third(largest.k_eff_pred["fixed-base-OR"]), es + "k_eff_pred", "value"),
        ("mean_activity", "IV A", "largest relative deviation of the mean activity of clustered starts from rho_full H_C at 50 times, % (text: within 1.5%)", f"{100 * (equal.activity_ratio - 1).abs().max():.2f}", et + "activity_ratio", "maximum over two models, five sizes and five times"),
        ("equal_times_sets", "App. D", "surviving dual sets behind H_C at each time", big(100000), "ancestor_clusters/equal_times.py: SETS", "value of the constant, repeated in text_numbers.py"),
        ("extinction_64", "IV A", "largest difference between P(T_C <= t) and exp(-b H_C) at these times, k = 64 (text: up to 0.08)", f"{extinct(lambda k: k == 64):.3f}", et + "difference", "maximum"),
        ("extinction_4096", "IV A", "the same, k >= 4096 (text: less than 0.005)", f"{extinct(lambda k: k >= 4096):.4f}", et + "difference", "maximum"),
        ("gap_contact_4", "App. D", "largest difference between P(T_C <= t) and the distribution for k_eff(1/2) independent seeds, k = 16384, contact process, four digits", f"{gap.largest_gap['cp-0.15']:.4f}", AC + "gap_sampling.csv: largest_gap", "value"),
        ("gap_or_4", "App. D", "the same, OR", f"{gap.largest_gap['fixed-base-OR']:.4f}", AC + "gap_sampling.csv: largest_gap", "value"),
        ("gap_sampling_contact", "App. D", "size of this difference that sampling alone exceeds in 5% of cases, contact process", f"{gap.sampling_95['cp-0.15']:.4f}", AC + "gap_sampling.csv: sampling_95", "95% quantile of 2000 samples"),
        ("gap_sampling_or", "App. D", "the same, OR", f"{gap.sampling_95['fixed-base-OR']:.4f}", AC + "gap_sampling.csv: sampling_95", "95% quantile of 2000 samples"),
        ("averaging_change", "App. D", "largest change of a predicted probability if the exponential instead of H_A is averaged over starts, in units of 1e-4 (text: less than 1e-4)", f"{1e4 * average[['largest_change', 'largest_change_direct']].max().max():.2f}", AC + "average_in_exponent.csv: largest_change, largest_change_direct", "maximum over seven types of start"),
        ("averaging_variation", "App. D", "largest coefficient of variation of H_A between starts of one type, % (text: at most 2%)", f"{100 * average.variation_of_H.max():.2f}", AC + "average_in_exponent.csv: variation_of_H", "maximum"),
        ("rule_pairs_sign_of_D", "VI E", "pairs of rules whose contrast has the sign of the difference of D", str(right("dD")), AC + "late_form.csv: dD, measured", "count"),
        ("late_form_signs", "App. D", "pairs of rules with the right sign if b(t) is replaced by its late form", str(right("predicted_late_form")), AC + "late_form.csv: predicted_late_form, measured", "count"),
        ("late_form_error", "App. D", "root-mean-square error of the contrasts of XOR in this case, percentage points", f"{rms((late.predicted_late_form - late.measured)[late.a == 'XOR']):.1f}", AC + "late_form.csv", "18 contrasts; the other 45 give the same rounded value"),
        ("xor_exponent_excess", "App. D", "excess of -ln P(T_C <= t) over k b(t) at the median, XOR, k = 16384, %", f"{100 * (area['fixed-base-XOR', 16384] - 1):.0f}", AC + "area_law_clusters.csv: ratio", "value"),
        ("slope_range_corrected", "App. D", "slope of D with ln(1/epsilon) for other choices, with the correction", span(choices[choices.term_linear_in_epsilon].slope, 3), AC + "slope_choices.csv: slope", "range"),
        ("slope_range_plain", "App. D", "the same without the correction", span(choices[~choices.term_linear_in_epsilon].slope, 3), AC + "slope_choices.csv: slope", "range"),
        ("k_eff_departure_64", "App. D", "largest departure of k_eff(u) from its value at the median, u between 5% and 95%, k = 64, % (text: up to about 30%)", f"{100 * (departure.xs(64, level='k').max() - 1):.0f}", es + "ln_k_eff_deviation", "100 [exp(value) - 1], maximum over contact process, OR and XOR"),
        ("k_eff_departure_16384", "App. D", "the same, k = 16384 (text: a few percent)", span(100 * (departure.xs(16384, level="k") - 1)), es + "ln_k_eff_deviation", "range over contact process, OR and XOR"),
        ("size_distribution_times", "Fig. 2 caption, App. D", "mu t at which the distribution of N is shown, contact process and OR", both(shown.mu_t, 1), AC + "ancestor_clusters.csv: mu_t, representative", "value"),
        ("mean_ancestor_cluster", "IV A", "mean size of an ancestor cluster, contact process and OR", both(np.exp(laws.D), 0), AC + "laws.csv: D", "exp(D)"),
        ("prediction_large_clusters", "IV B", "largest deviation of the predicted mu Delta T for k >= 4096 (text: within 0.04)", f"{large[large.k >= 4096]['diff'].abs().max():.3f}", nf + "diff", "maximum"),
        ("prediction_xor", "IV B", "largest deviation for XOR with the geometric factor of OR, k >= 256 (text: within 0.06)", f"{(xor.mudT - xor.mudT_pred)[xor.k >= 256].abs().max():.3f}", AC + "xor_size.csv: mudT, mudT_pred", "maximum"),
        ("mean_cluster_closest", "IV C", "mean size of an ancestor cluster of the contact process at epsilon = 0.01", f"{np.exp(contact.D[0.01]):.0f}", AC + "contact_distance.csv: D", "exp(D)"),
        ("slope_corrected", "IV C", "slope of D with ln(1/epsilon), with a correction linear in epsilon", f"{fit.slope['D', 'ln(1/eps) and eps']:.3f}", AC + "distance_fits.csv: slope", "value"),
        ("prediction_divided", "IV D", "largest deviation of the predicted y for divided clusters, percentage points (text: at most 0.7)", f"{100 * (divided.y - divided.y_pred).abs().max():.2f}", nf + "y, y_pred, series divided", "maximum over 4 to 256 clusters"),
        ("rule_pairs", "VI E, Fig. 8", "pairs of rules within a setting, all three settings together", str(len(rule_pairs)), rp + "rows", "count"),
        ("rule_pairs_wrong_sign", "VI E", "of these, the number whose contrast has another sign than predicted (printed as one)", str(len(wrong)), rp + "measured, predicted", "count"),
        ("rule_pairs_standard_error", "Fig. 8 caption", "standard error of the predicted contrasts, percentage points", f"{contrasts.contrast_pred_se.mean():.1f}", rn + "contrast_pred_se", "mean over 18 contrasts"),
        ("calibration_error", "App. A", "largest standard error that the sampling error of f and h adds to the logarithm of the ratio of effects in a contrast of XOR, times 100 (text: at most 0.03%)", f"{calibration.calibration_se_percent.max():.3f}", AC + "calibration_error.csv: calibration_se_percent", "maximum over four rules and six conditions"),
        ("dual_set_times", "App. B", "number of times at which dual sets were sampled for Fig. 6(a)", str(len(get("early_identity"))), AC + "early_identity.csv", "rows"),
        ("lattice_agreement", "App. D", "largest mean difference of b(t) between two lattice sizes with L >= 40, % (text: within 3%)", f"{100 * lattices[lattices.L_small >= 40]['mean'].abs().max():.1f}", AC + "area_law.csv: mean", "maximum"),
        ("D_two_estimates", "App. D", "largest difference between the two estimates of D (text: at most 0.03)", f"{(laws.D - laws.DS).abs().max():.3f}", AC + "laws.csv: D, DS", "maximum over 31 cases"),
        ("D_drift", "App. D", "largest change of D between the two halves of the window (text: at most 0.04)", f"{laws.D_drift.abs().max():.3f}", AC + "laws.csv: D_drift", "maximum over 31 cases"),
        ("ln_mean_N", "App. D", "ln E[N] of the sampled ancestor clusters, contact process and OR", both(shown.ln_mean_N, 2), AC + "ancestor_clusters.csv: ln_mean_N, representative", "value"),
        ("late_ln_ratio", "App. D", "late value of ln[S1(t)/b(t)], contact process and OR", both(laws.DS, 2), AC + "laws.csv: DS", "value"),
        ("accuracy", "App. D", "largest deviation of the predicted mu Delta T for k >= 256, divided clusters excluded (text: below 0.09)", f"{large['diff'].abs().max():.3f}", nf + "diff", "maximum over 46 cases"),
        ("accuracy_both_starts", "App. D", "the same if the random start is predicted as well (text: 0.10)", f"{large.diff_both.abs().max():.2f}", nf + "diff_both", "maximum over 46 cases"),
        ("contrast_error", "App. D", "root-mean-square error of the contrasts with XOR, percentage points", f"{rms(contrasts.contrast_pred - contrasts.contrast):.1f}", rn + "contrast, contrast_pred", "18 contrasts"),
        ("contrast_error_common_time", "App. D", "the same with a common E[T_R] in each setting", f"{rms(contrasts.contrast_common_tau - contrasts.contrast):.1f}", rn + "contrast_common_tau", "18 contrasts"),
    ]


def equal_perimeter_entries():
    """Numbers from results/equal_perimeter/ (Sec. IV D, Appendix D, Table VII) and two numbers that follow from D of the contact process."""
    get = lambda name: table("equal_perimeter", f"{name}.csv")
    EP, AC = "results/equal_perimeter/", "results/ancestor_clusters/"
    starts, seeds, means = get("starts").set_index("start"), get("effective_seeds").set_index("start"), get("mean_times").set_index("start")
    at, contrasts, overlap = get("contrasts_t48").set_index(["start", "reference"]), get("contrasts"), get("overlap")
    calls = pd.read_csv(RESULTS.parent / "data" / "equal_perimeter" / "cells.csv").set_index("cell").arguments.map(json.loads)
    laws = table("ancestor_clusters", "laws.csv").set_index("case").loc["cp-0.15"]
    clusters = table("ancestor_clusters", "effective_seeds.csv")
    clusters = clusters[(clusters.series == "number") & (clusters.case == "cp-0.15")].set_index("k").loc[1024]
    combs = ["C6", "C4", "V", "W"]
    need(list(starts.index[:5]) == ["U", "C6", "C4", "V", "W"] and (starts.loc[["U", *combs]].nunique() == 1)[["sites", "perimeter", "box_width", "box_height", "active_2", "active_3", "active_4", "inactive_1", "inactive_2"]].all(),
         "the combs do not share their numbers")
    u = starts.loc["U"]
    t48 = int(at.t.iloc[0])
    side = contrasts[(contrasts.reference == "U") & contrasts.start.isin(combs)]
    window = side[(side.t >= 32) & (side.t <= 68)]
    share = contrasts[(contrasts.start == "V") & (contrasts.reference == "U")].set_index("t").F_reference
    v, wv, mirror, square = at.loc[("V", "U")], at.loc[("W", "V")], at.loc[("Vp", "V")], at.loc[("S", "U")]
    excess = 100 * (seeds.k_eff_pred / seeds.k_eff - 1)
    brackets = lambda r: f"{r.d_F:.4f}({1e4 * r.d_F_se:.0f})"
    es, c48, cs, st = EP + "effective_seeds.csv: ", EP + "contrasts_t48.csv: ", EP + "contrasts.csv: ", EP + "starts.csv: "
    even, crowded = "comb with the gaps 8, 8, 8 (U)", "comb with the gaps 2, 2, 20 (V)"
    out = [
        ("comb_sites", "IV D, App. D, Table VII", "sites of every start", str(int(u.sites)), st + "sites", "value"),
        ("comb_k_eff_even", "IV D", f"effective number of seeds at the median extinction time, {even}", f"{seeds.k_eff['U']:.0f}", es + "k_eff", "ln(1/2)/ln[1 - S1(t)] at the median t of the extinction time"),
        ("comb_k_eff_uneven", "IV D", f"the same, {crowded}", f"{seeds.k_eff['V']:.0f}", es + "k_eff", "value"),
        ("comb_k_eff_even_predicted", "IV D", f"predicted effective number, {even}", f"{seeds.k_eff_pred['U']:.0f}", es + "k_eff_pred", "from exp[-b(t) H_A(t)]"),
        ("comb_k_eff_uneven_predicted", "IV D", f"the same, {crowded}", f"{seeds.k_eff_pred['V']:.0f}", es + "k_eff_pred", "value"),
        ("comb_time", "IV D, App. D, Table VII", "time of the comparison, in mean recovery times", str(t48), c48 + "t", "value"),
        ("comb_time_mu", "IV D", "this time in units of 1/mu", f"{laws.mu * t48:.1f}", AC + "laws.csv: mu, case cp-0.15", "mu t"),
        ("comb_extinct_share", "IV D", "runs of U and of V that have ended at this time, % (text: about 60%)", span([100 * v.F_reference, 100 * v.F_start]), c48 + "F_reference, F_start; V against U", "100 F"),
        ("comb_predicted_side", "IV D", "ln(H_V/H_U) at this time", f"{v.d_H:.4f}", c48 + "d_H; V against U", "value"),
        ("comb_measured_side", "IV D", "ln[ln F_V/ln F_U] at this time", f"{v.d_F:.4f}", c48 + "d_F; V against U", "value"),
        ("comb_measured_side_error", "IV D", "its standard error", f"{v.d_F_se:.4f}", c48 + "d_F_se; V against U", "value"),
        ("comb_perimeter", "App. D", "perimeter of a comb, edges between an active and an inactive site", str(int(u.perimeter)), st + "perimeter", "value, the same for the five combs"),
        ("comb_box", "App. D", "bounding rectangle of a comb (printed with a multiplication sign)", f"{int(u.box_width)} x {int(u.box_height)}", st + "box_width, box_height", "value"),
        ("comb_active_neighbors", "App. D", "sites of a comb with two, three and four active nearest neighbors", f"{int(u.active_2)}, {int(u.active_3)}, {int(u.active_4)}", st + "active_2, active_3, active_4", "value"),
        ("comb_inactive_neighbors", "App. D", "inactive sites with one and two active nearest neighbors", f"{int(u.inactive_1)}, {int(u.inactive_2)}", st + "inactive_1, inactive_2", "value"),
        ("comb_runs", "App. D", "contagions from each start (printed as a power of ten)", big(int(means.runs.min())), EP + "mean_times.csv: runs", "value, the same for all starts"),
        ("comb_lattice", "App. D, Table VII", "lattice size", str(calls["dual"]["L"]), "data/equal_perimeter/cells.csv: arguments", "L"),
        ("comb_dual_runs", "App. D", "runs from single sites behind H_A (printed as a power of ten)", big(calls["dual"]["runs"]), "data/equal_perimeter/cells.csv: arguments of the call dual", "runs"),
        ("comb_dual_sets", "App. D", "largest number of surviving dual sets used at one time (printed as a power of ten)", big(int(overlap.runs_used.max())), EP + "overlap.csv: runs_used", "maximum"),
        ("comb_dual_times", "App. D", "first and last time at which H_A is sampled", f"{overlap.t.min()}-{overlap.t.max()}", EP + "overlap.csv: t", "range; every fourth time"),
        ("comb_sides_standard_errors", "App. D", "largest difference between the two sides at this time for the four combs of Table VII, in standard errors",
         f"{(at.D / at.D_se).abs()[[(a, 'U') for a in combs]].max():.1f}", c48 + "D, D_se; C6, C4, V, W against U", "max |D|/D_se"),
        ("comb_square_difference", "App. D", "difference between the two sides at this time for the square", f"{square.D:.3f}", c48 + "D; S against U", "value"),
        ("comb_position_difference", "App. D", "g(F_W) - g(F_V), the combs with the gaps 2, 20, 2 and 2, 2, 20", f"{wv.d_F:.4f}", c48 + "d_F; W against V", "value"),
        ("comb_position_difference_error", "App. D", "its standard error", f"{wv.d_F_se:.4f}", c48 + "d_F_se; W against V", "value"),
        ("comb_position_difference_predicted", "App. D", "ln(H_W/H_V)", f"{wv.d_H:.4f}", c48 + "d_H; W against V", "value"),
        ("comb_window_times", "App. D", "times of the next statement", f"{window.t.min()}-{window.t.max()}", cs + "t", "range"),
        ("comb_window_shares", "App. D", "runs from U that have ended at these two times, %", f"{100 * share[32]:.0f}-{100 * share[68]:.0f}", cs + "F_reference; reference U", "100 F"),
        ("comb_window_difference", "App. D", "largest difference between the two sides for the four combs at these times, four digits (text: at most 0.006)", f"{window.D.abs().max():.4f}", cs + "D; C6, C4, V, W against U", "max |D| over ten times"),
        ("comb_early_difference", "App. D", "the same at t = 24", f"{side[side.t == 24].D.abs().max():.3f}", cs + "D; C6, C4, V, W against U", "max |D|"),
        ("comb_early_share", "App. D", "runs from U that have ended at t = 24, %", f"{100 * share[24]:.0f}", cs + "F_reference; reference U", "100 F"),
        ("comb_survival_form", "App. D", "ln[(1 - F_V)/(1 - F_U)] at t = 48, which would equal ln(H_V/H_U) if the probability of survival were proportional to H_A", f"{v.d_S:.3f}", c48 + "d_S; V against U", "value"),
        ("comb_mirror", "App. D", "g(F) of the mirror image of V minus g(F_V) at t = 48", f"{mirror.d_F:.3f}", c48 + "d_F; Vp against V", "value"),
        ("comb_mirror_error", "App. D", "its standard error", f"{mirror.d_F_se:.3f}", c48 + "d_F_se; Vp against V", "value"),
        ("comb_k_eff_excess", "App. D", "excess of the predicted over the measured effective number, the six combs, %", span(excess.drop("S")), es + "k_eff, k_eff_pred", "100 (k_eff_pred/k_eff - 1), range"),
        ("comb_k_eff_excess_square", "App. D", "the same for the square", f"{excess['S']:.0f}", es + "k_eff, k_eff_pred", "value"),
        ("comb_resamples", "App. D", "resamples behind the standard errors", str(int(at.d_F_valid.max())), c48 + "d_F_valid", "number of resamples in which the quantity is defined, here all"),
        ("comb_batches", "App. D", "batches of runs that are resampled", str(calls["dual"]["batches"]), "data/equal_perimeter/cells.csv: arguments", "batches, the same in all calls"),
        ("comb_predicted_side_error", "Table VII caption", "largest standard error of a predicted side at t = 48 (text: at most 0.0005; 0.0002 for the combs)", f"{at.d_H_se[[(a, 'U') for a in [*combs, 'S']]].max():.4f}", c48 + "d_H_se", "maximum over the five rows"),
        ("comb_table_U_k_eff", "Table VII", f"effective number of seeds, measured/predicted, {starts.description['U']}", f"{seeds.k_eff['U']:.1f}/{seeds.k_eff_pred['U']:.1f}", es + "k_eff, k_eff_pred", "values"),
    ]
    for a in [*combs, "S"]:
        r, name = at.loc[(a, "U")], starts.description[a]
        out += [(f"comb_table_{a}_k_eff", "Table VII", f"effective number of seeds, measured/predicted, {name}", f"{seeds.k_eff[a]:.1f}/{seeds.k_eff_pred[a]:.1f}", es + "k_eff, k_eff_pred", "values"),
                (f"comb_table_{a}_predicted", "Table VII", f"ln(H_A/H_U) at t = 48, {name}", f"{r.d_H:.4f}", c48 + f"d_H; {a} against U", "value"),
                (f"comb_table_{a}_measured", "Table VII", f"g(F_A) - g(F_U) at t = 48, {name} (standard error of the last digits)", brackets(r), c48 + f"d_F, d_F_se; {a} against U", "value and standard error")]
    out += [
        ("limit_1024_contact", "IV A", "limit k exp(-D) for 1024 seeds, contact process (text: about 126)", f"{1024 * np.exp(-laws.D):.0f}", AC + "laws.csv: D, case cp-0.15", "1024 exp(-D)"),
        ("k_eff_1024_contact", "IV A, Table VI", "effective number of 1024 clustered seeds at the median extinction time, contact process", f"{clusters.k_eff:.0f}", AC + "effective_seeds.csv: k_eff", "value"),
        ("k_eff_1024_contact_predicted", "IV A, Table VI", "the same, predicted", f"{clusters.k_eff_pred:.0f}", AC + "effective_seeds.csv: k_eff_pred", "value"),
        ("gumbel_shift_contact", "VII", "limiting shift between the two distributions in standard deviations of the Gumbel law, contact process", f"{np.sqrt(6) * laws.D / np.pi:.1f}", AC + "laws.csv: D, case cp-0.15", "sqrt(6) D/pi"),
    ]
    return out


def entries():
    y = {(s, L, r): M.matched(s, r, L)["y"] for s, L in PLACES for r in MAIN_RULES}
    grid = {(s, L, r): M.grid(s, r, L) for s, L in PLACES for r in MAIN_RULES}
    small = lambda setting, a, b: E.critical_points(setting)[a]["center"] / E.critical_points(setting)[b]["center"] - 1
    z = C["critical"]
    pe, cm, cp, dr, dcn = (T + f for f in ("placement_effects.csv", "contrasts_main.csv", "critical_points.csv", "discount_rules.csv", "discount_contrasts.csv"))
    epsgrid, first, calibration = T + "placement_effects_by_distance.csv: y", "data/main/*/arrivals.csv.gz (cells first_step-*)", "data/main/*/fade_calibration.csv"
    c, common = course_cells(), table("timing_scope", "M_prediction_common.csv").set_index(["setting", "L"])
    m = c.loc[[f"M-{s}-{L}-{r}" for s, L in PLACES for r in COURSE_RULES]]
    base_or = series("M-base-160-OR")
    rate = table("timing_scope", "W_rule_and_rate.csv").set_index(["contrast", "quantity"])
    equal = table("calibrated_equal", "E_contrasts.csv")
    graph = table("timing_scope", "N_types.csv").set_index(["graph", "rule"])
    ny = "N_types.csv: y_pooled (torus), y_graph_mean (altered graphs)"
    shift = {s: 100 * (C[s]["fade_calibration"]["beta"] / E.preliminary_center(s, "XOR") - 1) for s in SETTINGS}
    shares = {(s, a): 100 * M.first_step_shares(s, 160)[a][1:].sum() for s in SETTINGS for a in "CR"}
    four = [v for r in CALIBRATED for v in discount_contrast("XOR", r)]
    cc, cs, tc = TS + "cells.csv", TS + "series.csv.gz", TS + "M_prediction_common.csv"
    beside = rows("timing_scope", "N_beside_G.csv").set_index(["rule", "point"])
    out = [
        # III. Carrier model and comparison of rules
        *[(f"walk_length_{s}", "III C", f"hops of a walk, {s}", f"{walk(s)[0]}", CONFIGURATION, "settings") for s in SETTINGS],
        *[(f"recovery_probability_{s}", "III C", f"probability of recovery per step, {s}", f"{walk(s)[1]:g}", CONFIGURATION, "settings") for s in SETTINGS],
        *[(f"initially_active_{L}", "III C", f"initially active sites at L = {L} (1% of the sites)", str(initial_sites(L)), "analysis/common.py: initial_sites", "L*L // 100") for L in SIZES],
        ("coin_h", "III B, Table I", "h of COIN (printed as 1/2)", f"{C['coin_h']:g}", CONFIGURATION, "main.coin_h"),
        ("loss_c", "III B, Table I", "c of LOSS", f"{C['loss_c']:g}", CONFIGURATION, "main.loss_c"),
        ("loss_xor_critical_distance", "III B", "largest relative distance of the estimated critical points of LOSS and XOR, % (the text gives the bound, within 3%)",
         f"{100 * max(abs(small(s, 'LOSS', 'XOR')) for s in SETTINGS):.2f}", cp + ": beta_c", "max |LOSS/XOR - 1|"),
        ("fade_f_base", "Fig. 3 caption", "f of FADE, base", f"{D.fade_parameter('base'):.4f}", calibration, "equal contaminated arrivals of FADE and XOR"),
        ("snapshot_lattice", "Fig. 3 caption", "lattice size of the example runs", str(CONFIG["illustration"]["L"]), CONFIGURATION, "illustration.L"),
        ("snapshot_sites", "Fig. 3 caption", "initially active sites of the example runs", str(CONFIG["illustration"]["k"]), CONFIGURATION, "illustration.k"),
        ("epsilon_matched", "III C", "relative distance of distance matching, which also sets the targets", f"{C['eps_matched']:g}", CONFIGURATION, "main.eps_matched"),
        ("epsilon_smallest", "App. E", "smallest relative distance", f"{min(C['eps']):.2f}", CONFIGURATION, "main.eps"),
        ("epsilon_largest", "App. E", "largest relative distance", f"{max(C['eps']):.2f}", CONFIGURATION, "main.eps"),
        ("tau_mismatch_main", "App. A", "largest deviation of tau from its target, main comparison, %",
         f"{100 * max(abs(M.matched(s, r, L)['tau'] / D.main_target(s, L) - 1) for s, L in PLACES for r in MAIN_RULES):.1f}", pe + ": tau", "max |tau/tau* - 1|"),
        ("tau_mismatch_discount", "App. A", "largest deviation of tau from its target, discounting rules, %",
         f"{100 * max(abs(X.matched(s, r, L)['tau'] / D.discount_target(s, L) - 1) for s, L in PLACES for r in X.RULES):.1f}", "data/discount/*/extinction_times.csv.gz", "max |tau/tau* - 1|"),
        # VI A. Size of the effect
        ("shortening", "abstract, VI A", "shortening of the mean extinction time at matched extinction time, %", span([100 * v for v in y.values()]), pe + ": y, extinction time", "100 y, range over five rules and six conditions"),
        ("rule_spread", "VI A", "largest difference between the effects of two rules within a condition, percentage points (text: at most five)",
         f"{max(100 * np.ptp([y[s, L, r] for r in MAIN_RULES]) for s, L in PLACES):.1f}", pe + ": y, extinction time", "largest minus smallest y of the five rules, maximum over six conditions"),
        # IV D. Compactness and local structure
        ("divided_runs", "Table II", "runs per start of the divided clusters and of the torus", big(int(c.runs["G-16-OR"])), cc + ": runs", "value"),
        ("one_percent_exchanged", "IV D", "part of the effect removed when 1% of the edges are exchanged, % (text: about a quarter)",
         span([100 * (1 - graph_y("rew1")["rew1", r] / graph_y("torus")["torus", r]) for r in ("OR", "XOR", "FADE")]), TS + ny, "1 - y(rew1)/y(torus), y(rew1) the mean over 20 graphs; range over three rules"),
        ("random_regular", "IV D", "shortening on random regular graphs, %", span([100 * graph_y("rrg")["rrg", r] for r in ("OR", "XOR", "FADE")]), TS + "N_types.csv: y_graph_mean, rrg", "100 y, mean over 20 graphs; range over three rules"),
        # V and App. G. Time course
        ("growth_gap", "App. G", "largest relative difference of a between the starts after 20 steps (40 in slow), % (text: within about 4%)", f"{growth_gap(20):.1f}", cs + ": new_C, n_C, new_R, n_R", "max |a_C/a_R - 1| over four rules and six conditions"),
        ("first_step_log_ratio", "App. G", "log ratio after the first step (OR, base, L = 160)", f"{base_or.ln_nR_over_nC[1]:.2f}", cs + ": ln_nR_over_nC at t = 1", "value"),
        ("late_deficit_or_base", "App. G", "late deficit (OR, base, L = 160)", f"{c.lB['M-base-160-OR']:.2f}", cc + ": lB", "value"),
        ("late_deficit_factor", "V", "the same as a factor in active sites", span(np.exp(m.lB)), cc + ": lB", "exp, range"),
        ("settled_by_rule", "App. G", "step from which the log ratio is settled within the window, each of the four rules separately, % of the target", span([100 * m.t_amp_window_steps[f"M-{s}-{L}-{r}"] / D.main_target(s, L) for s, L in PLACES for r in COURSE_RULES]), cc + ": t_amp_window_steps", "100 t_s/tau*, range over 24 cells"),
        ("realized_when_settled", "V", "largest part of Delta T realized when the log ratio has settled, % (text: at most about 0.1%)", f"{realized_when_settled():.1f}", f"{cs}: dT_so_far; {cc}: dT_steps; {tc}: t_amp_common_window_steps", "maximum over 24 cells"),
        ("half_realized", "V", "step at which half of Delta T is realized, % of the target (text: about three quarters)",
         span([100 * m.t_life50_steps[f"M-{s}-{L}-{r}"] / D.main_target(s, L) for s, L in PLACES for r in COURSE_RULES]), cc + ": t_life50_steps", "range over 24 cells"),
        # VI C. Cancellation and weakening; switches of the rule
        ("first_step_runs", "Fig. 17 caption", "one-step runs per start", big(C["first_step_runs"] // 2), CONFIGURATION, "main.first_step_runs / 2 starts"),
        ("xor_or_percent", "VI C", "XOR:OR at matched extinction time, %", one([v[0] for v in main_contrast("XOR", "OR")]), cm + ": contrast_percent", "all six values round to this"),
        ("switch_step_share", "App. G, Suppl. Sec. SII", "a switch after 20 steps in base or 40 in slow, % of the target", one([100 * t / D.main_target(s, 160) for s, t in (("base", 20), ("slow", 40))]), pe + ": tau, distance", "100 s/tau*"),
        ("switch_covered", "Suppl. Sec. SII", "share of the distance in the late deficit covered at these switches (text: about nine tenths)", span(switch_position((20, 40)), 2), TS + "W_position.csv: position, lB", "range over two settings and two directions"),
        ("switch_first_step", "Suppl. Sec. SII", "the same for a switch after the first step (text: less than a fifth)", span(switch_position((1, 1)), 2), TS + "W_position.csv: position, lB", "range over two settings and two directions"),
        ("switch_comparisons", "Suppl. Fig. S2 caption, Suppl. Table S1 caption", "comparisons for which the intervals of the switched runs are adjusted, per quantity: 24 runs with a switch between OR and XOR, each compared with the first and with the second rule throughout",
         str(int(rows("timing_scope", "counts.csv", summary="W_differences", quantity="lB").comparisons.iloc[0])), TS + "counts.csv: comparisons, W_differences; " + TS + "W_differences.csv: rows with kind and role primary, quantity lB",
         "24 switched runs times two references; the open symbols of Fig. S2 use the 24 comparisons with reference 'first rule throughout'"),
        # Equal adoption probability
        ("equal_beta_xor", "Suppl. Sec. SII", "y of XOR at the adoption probability matched for OR (base, L = 160)", f"{rate.value_a['rule at the OR rate: XOR-OR', 'y']:.3f}", TS + "W_rule_and_rate.csv: value_a, y", "value"),
        ("equal_beta_or", "Suppl. Sec. SII", "y of OR there", f"{rate.value_b['rule at the OR rate: XOR-OR', 'y']:.3f}", TS + "W_rule_and_rate.csv: value_b, y", "value"),
        ("equal_beta_points", "App. E, VI D", "y of OR minus y of the other rule there, percentage points", span(-equal[equal.quantity == "y"].difference_pp, 1), CE + "E_contrasts.csv: difference_pp, y", "range over four rules and six conditions"),
        ("equal_beta_comparisons", "Fig. 12 caption", "comparisons with OR at equal adoption probability", str(int((equal.quantity == "y").sum())), CE + "E_contrasts.csv", "rows with quantity y"),
        # VI D. Equal transmission
        ("discount_runs", "Fig. 7 caption", "runs per start of the discounting rules", big(DC["extinction_time_runs"]), CONFIGURATION, "discount.extinction_time_runs"),
        ("xor_calibrated", "VI D", "size of the contrasts of XOR with the four calibrated rules, %", span([abs(v[0]) for v in four]), dcn + ": contrast_percent", "range over four rules and six conditions"),
        ("decay_rates_of_starts", "App. G", "largest relative difference between the decay rates of the two starts in the window, % (text: at most 0.9%)", f"{100 * max(abs(m.lamC_per_step / m.lam_per_step - 1)):.1f}", cc + ": lamC_per_step, lam_per_step", "maximum over 24 cells"),
        # Appendix A
        ("step_limit", "App. A", "largest number of steps", big(CONFIG["step_limit"]), CONFIGURATION, "step_limit"),
        ("grid_runs", "App. A", "runs per start at each of the five adoption probabilities around a target", big(DC["grid"]["runs"]), CONFIGURATION, "discount.grid"),
        ("calibration_lattice", "App. A", "lattice of the runs used for calibration", str(C["fade_calibration"]["L"]), CONFIGURATION, "main.fade_calibration"),
        ("calibration_steps", "App. A", "their number of steps", str(C["fade_calibration"]["steps"]), CONFIGURATION, "main.fade_calibration"),
        ("calibration_runs", "App. A", "their number", str(C["fade_calibration"]["runs"]), CONFIGURATION, "main.fade_calibration"),
        ("calibration_beta_offset", "App. A", "largest distance of their adoption probability from the preliminary estimate of the critical point of XOR, % (the text gives the bound, within 1.2%)", f"{max(abs(v) for v in shift.values()):.2f}", "data/main/*/critical_*.csv.gz (preliminary cells)", "max |beta/estimate - 1|"),
        # Appendix E
        ("decay_runs", "App. E", "decay runs per adoption probability", str(z["decay_runs"]), CONFIGURATION, "main.critical"),
        ("spreading_runs", "App. E", "spreading runs per adoption probability", big(z["spreading_runs"]), CONFIGURATION, "main.critical"),
        ("critical_grid_points", "App. E", "adoption probabilities per estimate (printed as nine)", str(z["points"]), CONFIGURATION, "main.critical"),
        ("critical_grid_half_width", "App. E", "half-width of their range, %", f"{100 * z['half_width']:g}", CONFIGURATION, "main.critical"),
        ("decay_window_larger", "App. E", "window of decay runs, larger lattice", str(z["decay_steps"]), CONFIGURATION, "main.critical"),
        ("decay_window_smaller", "App. E", "window of decay runs on the smaller lattice and of spreading runs", str(z["smaller_lattice_steps"]), CONFIGURATION, "main.critical"),
        ("bootstrap_resamples", "App. E", "bootstrap resamples", str(z["resamples"]), CONFIGURATION, "main.critical"),
        ("larger_lattice", "App. E", "larger lattice of the critical-point runs, base and slow", str(C["base"]["critical_L"][0]), CONFIGURATION, "main.base.critical_L"),
        ("larger_lattice_long", "App. E", "larger lattice of the critical-point runs, long", str(C["long"]["critical_L"][0]), CONFIGURATION, "main.long.critical_L"),
        ("systematic_shift", "App. E", "largest d_r, %", f"{max(100 * v['systematic'] for s in SETTINGS for v in E.critical_points(s).values()):.2f}", cp + ": systematic_shift_percent", "maximum over five rules and three settings"),
        ("shortening_distance", "App. E", "shortening at matched distance, %", span([100 * g[M.EPS]["y"] for g in grid.values()]), pe + ": y, distance", "100 y, range over five rules and six conditions"),
        ("rule_spread_distance", "App. E", "largest difference between two rules within a condition at matched distance, percentage points (text: up to six)",
         f"{max(100 * np.ptp([grid[s, L, r][M.EPS]['y'] for r in MAIN_RULES]) for s, L in PLACES):.1f}", pe + ": y, distance", "maximum over six conditions"),
        ("y_or_smallest_epsilon", "App. E", "y of OR at epsilon = 0.08, base, L = 160", f"{grid['base', 160, 'OR'][min(C['eps'])]['y']:.2f}", epsgrid, "value"),
        ("y_or_largest_epsilon", "App. E", "y of OR at epsilon = 0.30, base, L = 160", f"{grid['base', 160, 'OR'][max(C['eps'])]['y']:.2f}", epsgrid, "value"),
        ("equal_beta_inside_points", "App. E", "points of COIN, XOR, FADE and LOSS at the eight distances whose adoption probability lies within the range covered by OR in the same condition (printed as Fifty)",
         str(inside_range_of_or()[0]), epsgrid + ", beta", "count over four rules, eight distances and six conditions with min beta(OR) <= beta <= max beta(OR)"),
        ("equal_beta_inside_below", "App. E", "of these points, the number whose y lies below the straight-line interpolation of y of OR in beta (text: all of them)",
         str(inside_range_of_or()[1]), epsgrid + ", beta", "count"),
        # Appendix F
        ("main_contrasts", "App. F", "contrasts of the main comparison in one group", str(C["contrasts"]), CONFIGURATION, "main.contrasts"),
        ("z_main", "App. F", "their normal quantile", f"{M.Z:.3f}", CONFIGURATION, "normal quantile at 1 - 0.05/84/2"),
        ("discount_contrasts", "App. F", "contrasts of the discounting rules in one group", str(DC["contrasts"]), CONFIGURATION, "discount.contrasts"),
        ("z_discount", "App. F", "their normal quantile", f"{X.Z:.3f}", CONFIGURATION, "normal quantile at 1 - 0.05/66/2"),
        # Appendix G and Supplemental Material
        ("window_shift", "App. G", "largest change of the late deficit when the window is moved to 0.3-0.6 or 0.6-1 of the target (text: about 0.01 at most)",
         f"{max(abs(m[w] - m.lB).max() for w in ['early_lB', 'late_lB']):.2f}", cc + ": early_lB, late_lB, lB", "maximum over 24 cells"),
        ("accumulation", "App. G", "largest difference between the sum of the measured terms and the log ratio up to the end of the window (text: within 0.011)",
         f"{max(abs(d.growth - d.ln_nR_over_nC)[: int(np.floor(0.8 * D.main_target(s, L))) + 1].max() for s, L in PLACES for r in COURSE_RULES for d in [series(f'M-{s}-{L}-{r}')]):.3f}",
         cs + ": growth, ln_nR_over_nC", "maximum over 24 cells"),
        ("lead_time_excess_256", "App. G", "excess of the mean predicted y (lead-time estimate) over the mean observed y of the four rules, k = 256, %", span([100 * (common.predicted_over_observed[s, 160] - 1) for s in SETTINGS]), tc + ": predicted_over_observed, L = 160", "range over three settings"),
        ("lead_time_excess_1024", "App. G", "the same excess for k = 1024, % (text: about 4%)", span([100 * (common.predicted_over_observed[s, 320] - 1) for s in SETTINGS]), tc + ": predicted_over_observed, L = 320", "range over three settings"),
        ("first_step_a_random_3", "App. G", "adoptions per active site in the first step, random start, three digits (OR, base, L = 160)", f"{base_or.new_R[0] / base_or.n_R[0]:.3f}", cs + ": new_R, n_R at t = 0", "new_R/n_R"),
        ("first_step_a_clustered_3", "App. G", "the same, clustered start", f"{base_or.new_C[0] / base_or.n_C[0]:.3f}", cs + ": new_C, n_C at t = 0", "new_C/n_C"),
        ("rule_alone_y_or_then_xor", "Suppl. Sec. SII", "y after a switch of the rule alone from OR to XOR after 10 steps, at the adoption probability matched for OR (base, L = 160)", f"{c.y['W-base-OR2XOR-s10@OR']:.3f}", cc + ": y of W-base-OR2XOR-s10@OR", "value"),
        ("rule_alone_y_xor_then_or", "Suppl. Sec. SII", "the same for XOR followed by OR", f"{c.y['W-base-XOR2OR-s10@OR']:.3f}", cc + ": y of W-base-XOR2OR-s10@OR", "value"),
        ("window_start_share", "Suppl. Sec. SIII", "difference in the log ratio between XOR and a calibrated rule when the window begins, as a share of the difference in the late deficit",
         span(fixed_time(CALIBRATED_KEYS, "window start"), 2), CE + "D_fixed_times.csv: share, window start", "range over four rules and six conditions"),
        ("early_share_total", "Suppl. Sec. SIII", "the same after 10 steps (20 in slow), rules with the total transmission of XOR", span(fixed_time(CALIBRATED_KEYS[2:], "early"), 1), CE + "D_fixed_times.csv: share, early", "range over two rules and six conditions"),
        ("early_share_delta", "Suppl. Sec. SIII", "the same, rules with the mean placement discount of XOR", span(fixed_time(CALIBRATED_KEYS[:2], "early"), 2), CE + "D_fixed_times.csv: share, early", "range over two rules and six conditions"),
        ("early_resolved_total", "Suppl. Sec. SIII", "comparisons of the first kind in which the departure from the final value is resolved (of 12)",
         str(resolved(CALIBRATED_KEYS[2:], "early")), CE + "D_fixed_times.csv: classification, early", "count of rows classified as beyond or short of the final value"),
        ("early_resolved_delta", "Suppl. Sec. SIII", "the same for the second kind (of 12; printed as one)",
         str(resolved(CALIBRATED_KEYS[:2], "early")), CE + "D_fixed_times.csv: classification, early", "count of rows classified as beyond or short of the final value"),
        ("window_start_share_y", "Suppl. Sec. SIII", "part of the difference in y between XOR and a calibrated rule realized when the window begins, %",
         span(100 * rows("calibrated_equal", "D_course.csv", quantity="y", time="window start").share), CE + "D_course.csv: share; rows with quantity y, time window start", "100 share, range over four rules and six conditions"),
        # Appendix H
        ("target_divided", "App. H", "target of the divided clusters (L = 320, k = 1024), steps", f"{c.tau_target['G-16-OR']:.1f}", cc + ": tau_target of G-*", "value"),
        ("target_graphs", "App. H", "target of the altered graphs (L = 160, k = 256), steps", f"{c.tau_target['N-torus-OR']:.1f}", cc + ": tau_target of N-*", "value"),
        ("y_or_16_clusters", "App. H", "y of OR for 16 clusters, where the mean fraction of active neighbors of an initially active site is about 0.82", f"{beside.y['OR', 'M=16']:.2f}", TS + "N_beside_G.csv: y, inner_share; point M=16",
         f"value; inner_share = {beside.inner_share['OR', 'M=16']:.2f}"),
        ("y_or_one_percent_exchanged", "App. H", "y of OR on the torus with 1% of the edges exchanged, at about the same fraction", f"{beside.y['OR', 'rew1']:.2f}", TS + "N_beside_G.csv: y, inner_share; point rew1",
         f"mean over 20 graphs; inner_share = {beside.inner_share['OR', 'rew1']:.2f}"),
        # Appendix I
        ("delta_calibrated_difference", "App. I", "largest difference between delta of FADE_delta or COIN_delta and delta of XOR in the one-step runs that give the reported delta (text: about 0.003 or less)",
         f"{max(abs(X.discounts(s, r, L)['delta'] - X.discounts(s, 'XOR', L)['delta']) for s, L in PLACES for r in ('FADE_delta', 'COIN_delta')):.3f}", dr + ": delta", "max |delta - delta_XOR| over two rules and six conditions"),
        ("delta_gap", "App. I", "smallest distance between delta of XOR and the possible values of delta of a nonincreasing sequence with its total transmission (text: at least 0.13)",
         f"{min(X.nonincreasing_range(s, L)[0] - X.discounts(s, 'XOR', L)['delta'] for s, L in PLACES):.2f}", T + "nonincreasing_discounts.csv: lowest_delta, delta_XOR", "minimum of lowest_delta - delta_XOR over six conditions"),
    ]
    out += ancestor_entries()
    out += equal_perimeter_entries()
    for r in MAIN_RULES:
        for s in SETTINGS:
            v = E.critical_points(s)[r]
            out.append((f"critical_point_{r}_{s}", "Table V", f"estimated critical point of {r}, {s} (statistical error of the last digit)", f"{v['center']:.6f}({1e6 * v['statistical'] * v['center']:.0f})", cp + ": beta_c, statistical_error_percent", "estimate and statistical error"))
    for L in SIZES:
        for s in SETTINGS:
            place = {("base", 160): "Table V, Fig. 6 caption, App. H, Suppl. Fig. S2 caption", ("slow", 160): "Table V, Suppl. Fig. S2 caption", ("base", 320): "Table V, App. H"}.get((s, L), "Table V")
            out.append((f"target_{s}_{L}", place, f"target of extinction-time matching, {s}, L = {L}", f"{D.main_target(s, L):.1f}", pe + ": tau, distance", "geometric mean over the five rules"))
    for r in MAIN_RULES:
        for L in SIZES:
            for s in SETTINGS:
                out.append((f"beta_{r}_{s}_{L}", "Table V", f"adoption probability of {r} in the main comparison, {s}, L = {L}", f"{M.matched(s, r, L)['beta']:.6f}", pe + ": beta, extinction time", "value"))
    for name, rule in (("f", "FADE"), ("f", "FADE_delta"), ("h", "COIN_delta"), ("h", "COIN_tot")):
        for s in SETTINGS:
            out.append((f"{name}_{rule}_{s}", "Table V", f"{name} of {rule}, {s}", f"{X.parameters(s)[rule]:.4f}", dr + ": parameter", "calibration"))
    d = pd.DataFrame(out, columns=["number", "place", "statement", "value", "source", "calculation"])
    need(not d.number.duplicated().any(), "duplicate names")
    return d


# names of the four calibrated rules in the cells of results/calibrated_equal/: mean placement discount (first two), total transmission
CALIBRATED_KEYS = ["FADEd", "COINd", "FADE", "COINt"]

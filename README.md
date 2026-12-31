# How spatial clustering reduces the effective number of seeds in subcritical contagion

Code and data for the article of this title. It asks how many independent chances to survive *k* initially active sites (seeds) give a subcritical lattice contagion. Neighboring sites often owe their survival to the same activity; the sets of starting sites that share a surviving contagion are called *ancestor clusters*. A large compact cluster of *k* seeds therefore becomes extinct like *k*/*m* widely separated ones, where *m* is the mean size of an ancestor cluster. The simulations measure this effective number of seeds and the placement effect *y* = 1 − E[*T*<sub>C</sub>]/E[*T*<sub>R</sub>], the relative difference of the mean extinction times from a clustered (C) and a random (R) start, and compare them with predictions from sampled ancestor clusters. Two models are used: the contact process, and a contagion carried by moving packets on a torus with eight neighbors per site, in which a packet's contamination persists, weakens or is canceled at further active sites.

The repository contains the simulator, the definition and the statistical analysis of all simulations of the paper (its Tables II and III and the starts of equal perimeter of its Appendix D), a condensed record of the simulation runs, the values behind the figures and tables, and the numbers quoted in the text with their calculation. It contains no code that draws figures or typesets tables.

| Simulations (Tables II and III and Appendix D of the paper) | Code | Data and results |
|---|---|---|
| main comparison, distance matching, first-step arrivals; critical points; calibration of *f* | `analysis/`, experiment `main` | `data/main/`, `results/summaries/` |
| discounting rules (eleven rules) | `analysis/`, experiment `discount` | `data/discount/`, `results/summaries/` |
| time course of OR, COIN, XOR, FADE | `timing_scope/`, group `M` | `results/timing_scope/` |
| switch between OR and XOR or FADE; equal adoption probability for OR and XOR; switch at equal adoption probability | `timing_scope/`, group `W` | `results/timing_scope/` |
| size and number; divided clusters; altered graphs; correlations (COIN<sub>once</sub>) | `timing_scope/`, groups `S`, `G`, `N`, `K` | `results/timing_scope/` |
| time course of FADE<sub>δ</sub>, COIN<sub>δ</sub>, COIN<sub>tot</sub> | `calibrated_equal/`, group `D` | `results/calibrated_equal/` |
| COIN, XOR, FADE, LOSS at the adoption probability matched for OR | `calibrated_equal/`, group `E` | `results/calibrated_equal/` |
| all simulations of Table III: single active sites, fully active lattices, shapes of ancestor clusters, dual process, clustered and random starts with up to 16,384 sites; contact process | `ancestor_clusters/` | `results/ancestor_clusters/` |
| starts of 256 sites with equal perimeter and equal numbers of neighbors (Sec. IV D, Appendix D, Table VII); contact process | `equal_perimeter/` | `results/equal_perimeter/` |

## Quick check

Requirements: Linux, g++ with C++17 and OpenMP (tested with 13.3), and Python 3.10, for which the package versions in `requirements.txt` are fixed. No GPU. The check and the runs of `timing_scope/` and `calibrated_equal/` stop unless more than 5 GB are free on the file system they write to; for the check this is the system's temporary folder.

```
python3.10 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
OMP_NUM_THREADS=4 bash check.sh
```

`OMP_NUM_THREADS` is the number of threads of the simulator; without it all cores are used. The check takes about 2 minutes with four threads. It

- compiles the programs and tests the simulator against exact one-step probabilities;
- derives all 2,229 simulator calls of the main and the discount experiment from the configuration and compares them with `data/`;
- rebuilds the summaries of these two experiments (`results/summaries/`), the values of Figs. 3(a), 3(c), 12(a), 12(b) and 17(a) in `results/figure_values/` and the index `results/numbers_in_text.csv`, and compares them with the stored files. The index entries of the other simulations are read from the supplied `results/timing_scope/`, `results/calibrated_equal/` and `results/ancestor_clusters/`, which the quick check does not recompute; the values of Figs. 1, 2, 4, 6, 8 and 9 are not recomputed either;
- tests the cell definitions of `calibrated_equal/` (78 argument lists, and three cells with very few runs that are not runs of the paper);
- tests the programs of `ancestor_clusters/` with small simulator calls of its own (duality, limiting cases, direct counts);
- tests the program and the analysis of `equal_perimeter/`: the geometry of the starts, overlap numbers against direct counts, the same runs as `contact_process`, and the estimators on constructed outputs;
- tests the estimates of quantiles and effective numbers of seeds on constructed distributions, and the consistency of the supplied tables, among them the shift at all 567 quantiles and the predicted squares of Fig. 6(a);
- repeats fifteen original simulator calls that take little time and compares the SHA-256 of their output: eight of the main and the discount experiment, the three cheapest calls of the timing-and-scope experiment (preliminary scans of group `S`), and four calls of `ancestor_clusters/`.

It does not repeat the experiments, the resampling behind the stored standard errors, or the analysis of `timing_scope/`, `calibrated_equal/`, `ancestor_clusters/` and `equal_perimeter/`. For those see "Full rerun" and the four sections after it; any other original call can be repeated with `analysis/rerun.py`, `timing_scope/check_cells.py` and `ancestor_clusters/run.py check`, and `timing_scope/run_tests.sh` tests the estimators of the later simulations.

## Your own runs or settings

**A file of extinction times.** `analysis/placement_effect.py` computes *y*, its standard error and an interval from a CSV file with one row per run and the columns `start` (C or R) and `T`:

```
python analysis/placement_effect.py examples/extinction_times.csv
```

The runs must be independent, the numbers of runs from C and R may differ, and every run must have ended. For output of the simulator mode `extinction` always pass `--step-limit N` with the `steps` of the simulation: the simulator writes *N* + 1 for a run that is still active, and without the option this value is counted as an extinction time. With the option the script stops if such a run is present; censored times need another analysis. The interval is a 95% interval (`--level`) for one effect, without matching allowance or correction for several comparisons.

**Another setting.** `simulator/simulator.cpp` describes all modes and arguments. For example, `bash examples/own_setting.sh` runs FADE with *f* = 0.5, walks of 8 hops and recovery probability 0.3, and analyzes the result:

```
simulator/simulator extinction L=96 k=92 ell=8 gamma=0.3 rule=0,0,0.5,0,0,0.02 runs=2000 steps=20000 seed=1 > my_runs.csv
python analysis/placement_effect.py my_runs.csv --step-limit 20000
```

The rule is given as `q,c,f,h,perm,beta`: XOR has *q* = 1, LOSS *c* > 0, FADE *f* > 0, COIN *h* > 0, and OR none of them. Because all four at zero select OR, COIN with *h* = 0 has to be written as FADE with *f* = 1 (`0,0,1,0,0,beta`); *c* must be below 1. The mode `weights` applies the rules at active departures only and ignores the cleaning of LOSS, so it cannot be used for LOSS. This *q* is a switch of the simulator; it is not the ratio *q* of first-step transmissions in Sec. VI D of the paper, which is the column `q` of `results/summaries/first_step_transmission.csv`. A comparison between rules needs a common reference, such as equal mean extinction times of the random start; the adoption probabilities of other settings have to be matched first.

The other scripts in `analysis/` work on the experiments of the paper: they expect the calls listed in `cells.csv` and the folder layout of `data/`. The environment variable `DATA_DIR` points them to another folder with this layout, for example to the summaries of a full rerun.

## Contents

| Path | Content |
|---|---|
| `simulator/simulator.cpp` | the simulator; its header describes the model, the modes and the output |
| `config/experiments.json` | settings, rules, grids, numbers of runs and random-number seeds |
| `config/matched_rates.csv` | adoption probabilities at matched extinction time and calibrated parameters, input of `timing_scope/` and `calibrated_equal/` |
| `analysis/` | main and discount experiment: list of simulator calls (`cells.py`), critical points, placement effects, contrasts and intervals, numbers in the text; `placement_effect.py` for your own runs |
| `examples/` | extinction times of 200 pairs of runs (XOR, L = 64), and a simulation in another setting |
| `timing_scope/` | timing-and-scope experiment (groups `M`, `W`, `K`, `S`, `G`, `N`): definition, runs, analysis and tests |
| `calibrated_equal/` | time course of the calibrated rules and runs at equal adoption probability (groups `D`, `E`): definition, runs, analysis and tests |
| `ancestor_clusters/` | contact process, geometric factor, predictions from ancestor clusters and effective numbers of seeds: programs, runs, analysis and tests |
| `equal_perimeter/` | starts of equal perimeter in the contact process: program, runs, analysis and tests |
| `tests/` | tests of the simulator and of the analysis |
| `data/` | condensed simulation records, one folder per experiment and setting |
| `results/summaries/` | every value and interval of the main and the discount experiment |
| `results/figure_values/` | values of Figs. 1, 2, 3(a), 3(c), 4, 6, 8, 9, 12(a), 12(b) and 17(a) |
| `results/timing_scope/` | results of the timing-and-scope experiment |
| `results/calibrated_equal/` | results of groups `D` and `E` |
| `results/ancestor_clusters/` | results of `ancestor_clusters/` |
| `results/equal_perimeter/` | results of `equal_perimeter/` |
| `results/numbers_in_text.csv` | numbers quoted in the main text and Table V, and selected numbers of the appendices and the Supplemental Material, with their place (section, figure or table), source file, column and calculation |

## Names

| Rule | Contamination probability after 1, 2, 3, ... active departures |
|---|---|
| `OR` | 1, 1, 1, ... |
| `XOR` | 1, 0, 1, ... |
| `COIN` | 1, *h*, *h*, ... with *h* = 0.5; `COIN_delta`, `COIN_tot`: *h* calibrated to the placement discount or the total transmission of XOR |
| `COINP` | COIN<sub>once</sub> of the paper: the same probabilities as COIN, but drawn a single time, at the second active departure, and then kept |
| `FADE` | 1, 1−*f*, (1−*f*)², ... with *f* calibrated to the total transmission of XOR; `FADE_delta`: to its placement discount; `FADE_0.2` ... `FADE_1`: fixed *f* |
| `LOSS` | cleaned with probability *c* = 0.06 before every hop, whatever the number of departures |

The cells of `calibrated_equal/` and the cases of `ancestor_clusters/` are named with `FADEd`, `COINd` and `COINt` for `FADE_delta`, `COIN_delta` and `COIN_tot`.

Settings (hops of a walk, probability of recovery per step): `base` (6, 0.4), `long` (12, 0.4), `slow` (6, 0.2). A condition is a setting at one lattice size. C is the clustered and R the random start, `L` the lattice size, `k` the number of initially active sites, `beta` the adoption probability, `tau` the mean extinction time of the random start, `epsilon` the relative distance below the estimated critical point. The experiment `main` holds both matchings of the paper: `extinction time` (the main comparison) and `distance` (the check at `epsilon` = 0.15, and seven other distances).

| Symbol of the paper | Columns |
|---|---|
| placement effect *y* | `y` |
| late deficit Λ | `lB` (B is the ratio of the mean numbers of active sites, C over R, in the window 0.4–0.8 τ\*; `lB` = ln(1/B)); `early_lB`, `late_lB`: windows 0.3–0.6 and 0.6–1 |
| decay rate μ<sub>W</sub> of the random start in the window *W*; the same for the clustered start | `lam`, `lam_per_step`; `lamC`, `lamC_per_step` |
| Λ/(μ<sub>W</sub>τ), called lead-time estimate in the files; its ratio to *y* | `pred_y`; `pred_over_obs`, `predicted_over_observed` |
| Δ*T* and the step at which half of it is realized | `dT`, `dT_steps`; `t_life50`, `t_life50_steps` |
| step *t*<sub>s</sub> from which the log ratio is settled, checked through the end of the window *W* as in the paper | `t_amp_common_window_steps` (the criterion applied to the mean of the four log-ratio curves, relative to the mean of their window values), `t_amp_window_steps` (one rule) |
| the same step with a longer check | `t_amp_common_steps`, `t_amp_steps`: checked up to `checked_to_step` (`settle_checked_to_step` in `cells`), the last step before the resampling standard error of the log ratio first exceeds 0.05/3 after the end of the window, and at least the end of the window; for the common step the earliest of the four. A departure from the band that ends before this step moves the settling step later; the entry is empty only if the log ratio is outside the band at this step. In the 24 cells of group `M` both checks give the same step |
| adoptions per active site *a*<sub>C</sub>, *a*<sub>R</sub> (Sec. V, Appendix G) | not stored as columns: divide `new_C` by `n_C` and `new_R` by `n_R` in `series` (new adoptions in step `t`, mean number of active sites at its beginning) |
| log ratio ln(*n*<sub>R</sub>/*n*<sub>C</sub>); partial sums of Δ*T* | `ln_nR_over_nC`; `dT_so_far` (in `series`) |
| placement discount δ; reductions of the first-step transmission from the cluster and of the total transmission relative to OR | `delta`; `D_C`, `D_tot` |
| share φ of a switched run (Supplemental Material) | `position` |

The symbols of `ancestor_clusters/` (*S*<sub>1</sub>, *b*, *D*, *H*<sub>A</sub>, μ Δ*T*, *k*<sub>eff</sub>) are listed in the section "Ancestor clusters".

The columns `extinction_exponent_C` and `extinction_exponent_R` of `series` are another quantity, which the paper does not use: −ln[1 − *S*(*t*)]/*n*(*t*), with *S* the share of runs still active and *n* the mean number of active sites. They are empty unless at least 100 runs are still active and at least 100 have ended.

## Where to find the values of the paper

Paths are relative to `results/`; `S/` stands for `summaries/`, `T/` for `timing_scope/`, `C/` for `calibrated_equal/`, `A/` for `ancestor_clusters/`, `P/` for `equal_perimeter/`, `F/` for `figure_values/`. "S" before the number of a figure or table refers to the Supplemental Material.

| Paper | Files |
|---|---|
| Fig. 1 | (a) `F/fig1a_sites.csv`: `alive` = sites whose contagion is alive (the active sites of one run from the fully active lattice, which have the same distribution by self-duality), the 1024 random sites and the disk of the 1024 sites nearest to its center, each with `alive` = 1 if it is among them; mean numbers in the labels: `F/fig1a_mean_overlaps.csv`, where the compact start is a cluster grown breadth first on the four-neighbor lattice, not the disk; (b) `F/fig1b_extinction_times.csv`: fraction of runs extinct (`extinct`) against μ*t* for the clustered and the random start and, dashed in the figure, for *k*<sub>eff</sub> independent seeds; (c) `F/fig1c_effective_seeds.csv`: symbols `k_eff`, lines `k_eff_pred`, dotted `k_over_mean_N` (from `A/effective_seeds.csv`) |
| Fig. 2 | (a) `F/fig2a_cluster_sizes.csv`: `share_at_least`, `mean_N` (from `A/ancestor_sizes.csv`); (b) `F/fig2b_approach_to_D.csv` (symbols also in `A/ancestor_clusters.csv`) |
| Fig. 3 | `F/fig3a_active_sites.csv`, `F/fig3a_runs.csv` (a); `F/fig3c_contamination.csv` (c) |
| Fig. 4 | (a) `F/fig4a_shift.csv`: `shift` = μ[*t*<sub>R</sub>(*u*) − *t*<sub>C</sub>(*u*)] and `shift_pred` at the probabilities `u`; the figure has a symbol where `shown` is True and a line through all known predictions (from `A/quantile_shift.csv`); (b), (c) `F/fig4bc_number_of_sites.csv` (measured values from `A/pairs.csv`, XOR also in `A/xor_size.csv`); (d) `F/fig4d_density.csv` (`gap` in `A/pairs.csv`); (e) `F/fig4e_distance.csv` (`A/contact_distance.csv`, `A/no_fit.csv`); (f) `F/fig4f_divided_clusters.csv` (`A/no_fit.csv`, series `divided`; one cluster: the row of series `number` with `case` = `fixed-base-OR`, `L` = 320, `k` = 1024) |
| Fig. 5 | (a) `S/placement_effects.csv`, matching `extinction time`; (b) `T/G_six_points.csv`, `T/cells.csv` (cells `S-320-1024-*`, `G-*`); (c) `T/N_types.csv`: the torus from `y_pooled`, `y_pooled_se`; the altered graphs as means over the 20 graphs, `y_graph_mean`, `y_graph_mean_se` (`y_pooled` pools their runs first and differs slightly) |
| Fig. 6 | `F/fig6_time_course.csv`: lines and the predicted squares (`A/early_identity.csv`); every quantity of these runs in `T/series.csv.gz` (cells `M-base-160-*`); marked steps: `T/M_prediction_common.csv` (`t_amp_common_window_steps`; the curves of (a) end at `checked_to_step`), `T/cells.csv` (`t_life50_steps`) |
| Fig. 7 | `S/discount_rules.csv`, `S/discount_contrasts.csv` |
| Fig. 8 | (a), (b) `F/fig8ab_rules.csv` (`A/rules_no_cluster.csv`); (c) `F/fig8c_pairs_of_rules.csv`, oriented as in the figure (`A/rule_pairs.csv`) |
| Fig. 9 | `F/fig9_equal_times.csv`: `activity_ratio`, `exponent_ratio` (from `A/equal_times.csv`, which holds all five fractions *u*). In the figure the symbols are displaced horizontally |
| Fig. 10 | `S/critical_point_estimates.csv`, `S/critical_points.csv` |
| Fig. 11 | `S/placement_effects.csv`, `S/contrasts_main.csv`, matching `distance` |
| Fig. 12 | (a), (b) `F/fig12ab_lines_and_symbols.csv`: the lines (main experiment, eight distances; also in `S/placement_effects_by_distance.csv`), the critical points, the target, and the three large symbols. The symbols are runs of the timing-and-scope experiment (cells `M-base-160-OR`, `M-base-160-XOR`, `W-base-XOR@OR` in `T/cells.csv`, compared in `T/W_rule_and_rate.csv`), not the runs of the main comparison in Table V, whose adoption probabilities were located independently and differ in the fifth digit; (c) `C/E_contrasts.csv`, rows with `quantity` = `y`: `difference_pp`, `low_pp`, `high_pp` |
| Fig. 13 | `T/series.csv.gz`, `T/series_rule_differences.csv.gz`, `T/M_difference_course.csv`; the curves end at `checked_to_step` of `T/M_prediction_common.csv` |
| Fig. 14 | `T/cells.csv` (cells `S-*`), `T/S_contrasts.csv`, `T/S_one_rate.csv` |
| Fig. 15 | `T/G_contrasts.csv`, `T/N_contrasts.csv`, `T/N_beside_G.csv` |
| Fig. 16 | `S/discount_rules.csv`; shaded ranges: `S/nonincreasing_discounts.csv` |
| Fig. 17 | (a) `F/fig17a_first_step_shares.csv` (all conditions: `S/first_step_shares.csv`); (b), (c) `S/contrasts_main.csv`, matching `extinction time` |
| Table IV | arrivals: `data/main/*/fade_calibration.csv` (in the repository root); β: `main.<setting>.fade_calibration.beta` in `config/experiments.json`, also the call `fade_calibration` in `data/main/*/cells.csv` |
| Table V | `S/critical_points.csv`, `S/placement_effects.csv`, `S/discount_rules.csv`; as printed: `numbers_in_text.csv` |
| Table VI | `A/effective_seeds.csv`: `k_eff`, `k_eff_pred`, rows with `series` = `number` |
| Table VII | `P/effective_seeds.csv`: `k_eff`, `k_eff_pred`; `P/contrasts_t48.csv`: `d_H` (predicted), `d_F` and `d_F_se` (measured) of the rows with `reference` = U |
| Table VIII | `A/no_fit.csv`: `mudT`, `mudT_pred`. Upper part: rows with `dilute` = True of the series `number` and `distance`, for each `case` and `k` the largest `L`; lower part: series `conditions` |
| Table IX | `A/laws.csv`: `D` of the cases `match-<setting>-<rule>` |
| Table X | `C/E_contrasts.csv`: `beta`, `distance_OR`, `distance_rule`, and `value_a` of the rows `ratio_R` |
| Table XI | `T/cells.csv`: `lB`, `t_life50_steps`, `lam_per_step` (1/μ<sub>W</sub> is the mean of 1/`lam_per_step` over the four rules); `T/M_prediction_common.csv`: `t_amp_common_window_steps` |
| Table XII | `S/nonincreasing_discounts.csv` |
| Fig. S1 | `S/contrasts_checks.csv` |
| Fig. S2 | (a) `T/series_rule_differences.csv.gz`, `T/M_difference_course.csv`; (b), (c) `T/cells.csv` (`lB` of the cells `W-*` and `M-*`), `T/W_differences.csv` |
| Fig. S3 | `T/cells.csv` (`y` and `lB` of the cells `W-*`; horizontal lines: the cells `M-*` with the same rule throughout), `T/W_differences.csv` |
| Fig. S4 | curves, every step: `C/series.csv.gz` and `T/series.csv.gz`; symbols with bars: `C/D_fixed_times.csv` (`share`, `share_low`, `share_high`); `C/D_course.csv` holds the same shares at selected steps |
| Fig. S5 | `S/discount_contrasts.csv`, `S/discount_deviations.csv`. Panel (b) shows the contrasts `XOR:OR`, `FADE:OR`, `FADE_delta:OR` and `COIN_tot:OR`; `COIN_delta:OR` was not computed |
| Fig. S6 | `T/K_contrasts.csv`, `T/cells.csv` |
| Table S1 | `T/W_rule_and_rate.csv`: `value_a`, `value_b` (rows `y`) and `difference`, `low`, `high` (rows `lB`) of the contrasts `matched rule and rate together`, `rule at the OR rate`, `rule at the XOR rate`. β: `beta` of `M-base-160-XOR` and `M-base-160-OR` in `T/cells.csv`; a run at the adoption probability of the other rule (`W-base-XOR@OR`, `W-base-OR@XOR`) has no `beta` there and uses that rule's value (see `arguments` in `data/timing_scope/cells.csv`). ε = 1 − β/`beta_c`, with `beta_c` from `S/critical_points.csv` |
| the eight distances of Fig. 12(a), (b): rule contrasts | `S/contrasts_by_distance.csv` |
| Secs. VI C and VI D: first-step transmission and placement discount | `S/first_step_transmission.csv`, `S/first_step_shares.csv` |
| Appendix A: sampling error of the calibrated *f* and *h* | `A/calibration_error.csv` |
| Sec. IV D and Appendix D: starts of equal perimeter | `P/starts.csv`, `P/contrasts.csv`, `P/contrasts_t48.csv`, `P/effective_seeds.csv`; see "Starts of equal perimeter" |
| Appendix D: agreement of *b*(*t*) between lattice sizes; the two estimates of *D* | `A/area_law.csv`; `A/laws.csv` (`D`, `DS`) |
| Appendix D: continuation of *S*<sub>1</sub>(*t*); averaging of *H*<sub>A</sub>; sampling size of the largest difference of two distributions; late form of *b*(*t*); extrapolation for XOR; choices behind the slope of *D* | `A/survival_tail.csv`; `A/average_in_exponent.csv`; `A/gap_sampling.csv`; `A/late_form.csv`; `A/area_law_limit.csv`; `A/slope_choices.csv` |
| numbers quoted in the text | `numbers_in_text.csv`: the main text, the captions of Figs. 1–9, all entries of Table V, and a selection of the numbers of the appendices and the Supplemental Material (not every one). Each row names the files and columns and the calculation |

Figure 3(b) is a diagram, and Tables I–III describe the rules and the simulations.

A contrast `a:b` is 100(*y*<sub>a</sub>/*y*<sub>b</sub> − 1), so it is relative to the effect of `b`. Contrasts and interval ends are in percent. `band_log_percent` is 100 times the band of log(*y*/*y*<sub>line</sub>). In `critical_point_estimates.csv`, `valid_resamples` counts the bootstrap resamples that gave an estimate; the analysis requires at least 99% of them for the two estimates that enter the statistical error.

**Fig. 3(a).** The two runs are an illustration and enter no analysis: rule OR, setting base, *L* = 64, 40 initially active sites, adoption probability 0.85 times the critical point. Of 4,000 pairs of runs with seed 640064 (simulator mode `extinction`), the pair with the smallest sum of squared relative deviations of its two extinction times from the two means is shown: pair 498, counted from 0. `fig3a_runs.csv` gives these conditions, the random-number streams and the extinction times. `fig3a_active_sites.csv` lists the active sites at steps 0, 5, 15, 30 and 60 by `row` and `column`, both from 0 to 63 with periodic boundaries; the simulator's site number is `row` × 64 + `column`. `analysis/illustration.py` runs the simulator again and selects the pair.

## Data

`cells.csv` lists every simulator call of an experiment with its arguments, its seed and the SHA-256 of its output (the two calls behind Fig. 3(a) are made by `analysis/illustration.py` and are not listed). The outputs themselves (about 6 GB for the main and the discount experiment) are not included. They are condensed to the quantities the analysis uses:

| File | Content |
|---|---|
| `extinction_times.csv.gz` | for every call, the number of runs from C and from R that died out at step *T* (complete distribution); *T* one above the largest number of steps means still active |
| `critical_decay.csv.gz`, `critical_spreading.csv.gz` | number of active sites at the recorded times *t*, summed over batches of runs: columns `b0`, `b1`, ... Run *i* belongs to batch *i* mod *B*, with *B* = min(`runs`, 100). Decay runs have one run per batch (96 in the main runs; 64 or, in slow, 32 in the preliminary runs), spreading runs 100 batches. Columns beyond *B* are empty. The mean number of active sites is the sum of the columns divided by `runs` |
| `arrivals.csv.gz` | first-step arrivals at inactive sites of every run, `n0`, `n1`, ... by number of active departures; even runs start from C, odd runs from R |
| `fade_calibration.csv` | arrivals of the calibration runs of FADE, pooled |
| `critical_point_errors.csv` | bootstrap standard error of every critical-point estimate from 2,000 resamples of whole runs, and the number of resamples that gave an estimate |

Any listed call can be repeated, and its output has the recorded hash:

```
python analysis/rerun.py main base distance-OR-160      # calls whose name starts with this text
python analysis/rerun.py discount slow --save raw       # a whole setting; keeps the outputs in raw/
```

The exit code is 0 if all outputs are identical, 1 if one differs and 2 if a call failed. With `--save FOLDER`, an output with another hash is put into `FOLDER/different/`, and a restart checks the hash of the stored outputs before it skips them.

The random numbers do not depend on the number of threads. The recorded hashes were obtained with g++ 13.3 on x86-64, with and without `-march=native`.

## Selection criteria and additional runs

- **Search runs.** The adoption probabilities were located with short preliminary runs. In the bisection of the discount experiment 16 calls contain runs that reached the step limit (12,363 clustered and 18,258 random starts); the search uses the mean of the limited times. The scans of `timing_scope/` drop a point at which a run reached the limit and all points closer to the critical point. In the runs behind the results every contagion ended.
- **Critical points.** An estimate needs finite, nonzero curvatures on the whole grid, exactly one change from negative to positive, and curvatures of at most 2.5 in size on both sides of the change (`analysis/estimators.py`). None of the 2,000 resamples behind the errors of the two estimates used was rejected.
- **Fits of *D* against ln(1/ε).** A distance enters if its fit window has at least eight times and *D* changes by no more than 0.02, or three standard errors, between the halves of the window. All nine distances with ε ≤ 0.15 fulfill this. Their weights are given in Appendix D of the paper.
- **Predicted quantiles** start at the first probability at which *b*(*t*) is known, or at the 99.5% quantile of its resamples if that is larger. No point was lost to the second condition.
- **Additional outputs.** In `timing_scope/`, the cells in which the rule is switched at the adoption probability matched for XOR (the Supplemental Material reports the switches at that of OR); under OR this probability lies only 0.2% below the critical point, so that the runs last very long. In `distance_fits`, the fits of ln μ and the local slopes. `checks` and `area_law` are tests of the method.

## Full rerun

```
OMP_NUM_THREADS=100 bash run_all.sh
```

repeats the main and the discount experiment from the first run, writes the summaries to `new_data/` and `new_results/`, and compares them with `results/`. If an output differs from its recorded hash or a call fails, the remaining calls are still made, and the script then stops before the analysis with a nonzero exit code. On a 100-thread server (AMD EPYC 9355) the simulator calls took

| Hours | base | long | slow |
|---|---|---|---|
| main experiment, critical points | 1.4 | 10.4 | 1.2 |
| main experiment, extinction times | 2.0 | 5.8 | 3.8 |
| discount experiment, extinction times | 3.1 | 8.1 | 5.8 |

in total 42 hours.

`run_all.sh` can be interrupted and started again; stored outputs are verified, not trusted. The outputs need about 2 GB as compressed files. The resampling of whole runs for the critical points takes about half an hour per setting on one core.

## Timing-and-scope experiment

These simulations ask when the placement effect and its differences between rules arise, and over which starts, lattice sizes and graphs they hold. It uses the simulator mode `trajectory`, which records the number of active sites, the survivors, the new adoptions and the contaminated arrivals at every step. The adoption probabilities and target extinction times come from `config/matched_rates.csv` or from its own matching runs, with independent random streams.

| Group | Question and design |
|---|---|
| `M` | growth of the difference between the starts over time: OR, XOR, COIN, FADE in the three settings at L = 160, 320 |
| `W` | the rule changes at step *s*: XOR↔OR and FADE↔OR, base and slow, L = 160; also both switches at step 10 in base at one adoption probability throughout, that matched for OR or that matched for XOR |
| `K` | correlations within a packet: COINP (COIN<sub>once</sub>) against COIN at the same contamination probabilities |
| `S` | L = 160, 320, 640 and *k* = 64, 256, 1024 initially active sites, base |
| `G` | *k* = 1024 sites in 1, 4, 16, 64, 256 or 1024 clusters, base, L = 320. The group simulates 4, 16, 64 and 256 clusters; one cluster is taken from group `S`, and 1024 clusters are the random start itself, with zero effect and deficit by definition |
| `N` | the torus (`torus`), tori with 1% or 10% of the edges exchanged (`rew1`, `rew10`), and random regular graphs with eight neighbors per site (`rrg`); 20 realizations of each altered graph, 25,600 sites |

```
bash timing_scope/run_tests.sh                               # tests, about 8 minutes with TEST_THREADS=4
OMP_NUM_THREADS=16 bash timing_scope/run.sh smoke            # every group with very few runs
OMP_NUM_THREADS=90 bash timing_scope/run.sh main             # the experiment, about 8 hours with 90 threads
OMP_NUM_THREADS=90 bash timing_scope/run.sh main S G         # selected groups
python timing_scope/check_cells.py --sample                  # repeats the three cheapest original calls (preliminary scans of group S)
```

Compile first with `bash build.sh`; `run.sh` does not. More than 5 GB of free disk space are required. A stored cell is reused only if `simulator/simulator.cpp` and the compiled program are the ones that made it, otherwise the run stops: use a new output folder for another build. `OUTPUT_DIR` names the output folder of `timing_scope/` and of `calibrated_equal/` alike, so give each its own. The groups depend on each other in two ways:

| Group | Must have been run before | Also needed to complete its comparisons |
|---|---|---|
| `M`, `S` | – | – |
| `W` | – | `M` (runs with one rule throughout) |
| `K` | – | `M` (COIN) |
| `G` | `S` | – |
| `N` | `S` | `G` for `N_beside_G` only |

The adoption probabilities of `M`, `W` and `K` start from `config/matched_rates.csv`. A result whose runs are missing has the status `incomplete` and no estimates, only its labels and design values, so select rows by `status`; running the missing group later completes it.

The names of the main cells start with the group letter, for example `W-base-OR2XOR-s10` (rule OR in steps 0–9, then XOR); auxiliary calls start with `sens-`, `locate-` or `grid-`. `results/timing_scope/` holds one file per question; a run of your own writes the same files to `timing_scope/out/main/results/`:

| File | Content |
|---|---|
| `cells` | all estimates of every main cell with standard errors (columns with `_se`, empty where no error is available) |
| `series`, `series_rule_differences` (`.csv.gz`) | step by step, for the cells that have been run: active sites, survival, ln(*n*<sub>R</sub>/*n*<sub>C</sub>) and its parts, accumulated difference of the extinction times |
| `M_contrasts`, `M_log_terms`, `M_difference_course` | rule contrasts, the four terms of a difference in ln *y*, and the steps at which a difference between two rules first reaches 50% and 90% of its final value |
| `M_prediction_common`, `M_prediction_contrast` | lead-time estimate Λ/(μ E[*T*<sub>R</sub>]) against the measured effect, and the step from which the log ratio is settled |
| `W_differences`, `W_position`, `W_settled_step`, `W_rule_and_rate` | changed rule against each rule used throughout, and the parts of rule and adoption probability |
| `K_contrasts`, `S_contrasts`, `S_one_rate`, `S_size`, `S_difference_course`, `G_contrasts`, `G_six_points`, `G_steps`, `N_contrasts`, `N_types`, `N_beside_G` | comparisons of the other groups |
| `counts` | per table and quantity, the number of primary comparisons in each class; empty while a comparison of the family is missing |

The table under "Names" relates the columns to the symbols of the paper. In the labels of these files, "rate" stands for adoption probability and "amplitude" for the log ratio.

Intervals (columns `low`, `high`) are not all of the same kind:

| Files | Interval |
|---|---|
| `M_contrasts`, `K_contrasts`, `S_contrasts`, `G_contrasts`, `N_contrasts`, rows with `role` = primary | nominal 95% for all comparisons of the group and quantity together (Bonferroni; number in `family`), widened by the matching allowance (`allowance`). On the rewired and random graphs the unit is the graph and the quantile that of Student's *t* |
| `W_differences`, rows with `role` = primary | the same Bonferroni adjustment without a matching allowance, because the changed rules are not matched again. The family of 48 per quantity consists of the 24 runs with a switch between OR and XOR (`kind` = primary), each compared with the first and with the second rule used throughout (`reference`); the open symbols of Figs. S2(b) and S2(c) use the 24 comparisons with the first rule |
| rows with `role` = raw scale in the contrast tables and `W_differences`, and `W_rule_and_rate` | the quantile `z` of the group, but these rows are not counted in the family; `allowance` is 0 except for *y* in `M` and `K`. In `W_rule_and_rate`, and in comparisons with the two cells that end with OR at the adoption probability matched for XOR, only `lB` is classified; the other quantities keep their values and intervals with `classification` = not used. The three intervals of Table S1 are such rows: they use the quantile for 48 comparisons and are not among the 48 |
| `S_one_rate`, `S_size` | pointwise 95%, without adjustment or allowance |
| `G_steps` | adjusted for the 20 steps between neighboring numbers of clusters of one quantity, without allowance |
| `M_prediction_contrast` | adjusted for the 18 comparisons of the group, without allowance |
| `M_difference_course`, `S_difference_course` | the steps have pointwise 95% percentile intervals from the resamples (`first_step_50pct_low`, `first_step_50pct_high`, ...), without allowance |

`data/timing_scope/cells.csv` lists the simulator calls with their arguments, the final step limit, and the SHA-256 of their binary outputs (`timing_scope/list_cells.py` makes such a list from a finished run; it replaces the file named on its command line, so name a new file outside `data/` and `results/`).

## Calibrated rules and equal adoption probability

`calibrated_equal/` holds two further groups of runs in the simulator mode `trajectory`, with their own random numbers.

| Group | Question and design |
|---|---|
| `D` | time course of the three rules calibrated in addition to XOR: `FADEd`, `COINd` (the mean placement discount of XOR) and `COINt` (its total transmission), in the three settings at L = 160, 320, at matched extinction time (400,000 runs per start), and at 0.97 and 1.03 times the matched adoption probability for the matching allowance. They are compared with XOR and FADE of group `M` |
| `E` | XOR, COIN, FADE and LOSS at the adoption probability matched for OR, in the same six conditions (100,000 runs per start), compared with OR of group `M` |

```
bash calibrated_equal/run_tests.sh                           # cell definitions, about a few seconds
OMP_NUM_THREADS=16 bash calibrated_equal/run.sh smoke        # both groups with very few runs
OMP_NUM_THREADS=64 bash calibrated_equal/run.sh main         # about 2.3 hours with 64 threads
python timing_scope/check_cells.py E-base-160 data/calibrated_equal/cells.csv  # repeats four original calls
```

Compile first with `bash build.sh`. The analysis, also that of the stage `smoke`, reads the cells of group `M` from `timing_scope/out/main/` (`TIMING_OUTPUT_DIR` names another folder that contains `main/`), so `bash timing_scope/run.sh main M` must have been run before, with the same build of the simulator. It also reads `config/matched_rates.csv` and, for group `E`, `results/summaries/`. `results/calibrated_equal/` holds:

| File | Content |
|---|---|
| `cells` | all estimates of the cells of `D`, `E` and of the cells of `M` they are compared with, with standard errors |
| `series` (`.csv.gz`) | step by step for the cells of `D` and `E`, as in `results/timing_scope/`, which holds those of `M` |
| `D_contrasts`, `D_log_terms` | XOR against each calibrated rule: late deficit and ln *y*, raw differences, and the four terms of the difference in ln *y*. These two files and `D_course` also hold `FADEd` against `FADE` and `COINd` against `COINt` |
| `D_course` | difference `D` in the log ratio (`quantity` = `lB`) and in the accumulated effect (`y`) between XOR and a calibrated rule at selected steps (not every step: the first 20, or 40 in slow, then a coarser grid up to the end of the window; `time` names three of them), and as a share of its final value (`share`, `share_low`, `share_high`). For every step use the `series` files. `extinction_time_over_target_a` and `_b` are the measured mean extinction times of the random start of the two rules divided by the target; `part_random` and `part_clustered` split `D` into the contributions of the two starts |
| `D_fixed_times` | the difference in the log ratio after 10 steps (20 in slow; `time` = early) and when the window begins. `minus_final`, `se`, `low`, `high` and `classification` belong to its departure from the final value; `share`, `share_low`, `share_high` to the share of the final value |
| `D_first_passage` | steps at which the difference first reaches 50% and 90% of its final value |
| `E_contrasts` | each rule against OR at the adoption probability matched for OR: *y*, mean extinction times and their ratios to OR (`ratio_C`, `ratio_R`), late deficit in the window of OR, and the distances from the estimated critical points |
| `counts` | per table and quantity, the number of primary and replication comparisons in each class, for the family and for its parts; empty while a comparison of the family is missing |

Intervals: the column `interval` names the kind of every row that has an interval. Rows with `role` = primary or replication are nominal 95% for the 24 comparisons of their family together (`family`; the late deficit and ln *y* in `D_contrasts` and *y* in `E_contrasts` are three separate families), widened by the matching allowance in `D_contrasts`. In `D_fixed_times`, `low` and `high` are simultaneous for 48 comparisons, while `share_low` and `share_high` are pointwise 95% (`share_interval`); these pointwise intervals are the bars of Fig. S4. `D_course` and all other rows with an interval are pointwise 95%. The rows `ratio_C`, `ratio_R` and `ratio_C_over_ratio_R` of `E_contrasts` (Table IX) give an estimate and its standard error only, without an interval. The column `also_measured` says where the same comparison is measured in other simulations of this repository. `data/calibrated_equal/cells.csv` lists the simulator calls as `data/timing_scope/cells.csv` does.

## Ancestor clusters

`ancestor_clusters/` holds the simulations of Table III and everything that is computed from ancestor clusters (Secs. II and IV–VI, Appendix D).

| Program | Content |
|---|---|
| `simulator/simulator.cpp`, modes `trajectory` and `dual` | carrier model from one site (`k=1`), from the fully active lattice (`k` = *L*²) and from clustered and random starts; dual process of OR and LOSS with the shapes of the surviving dual sets |
| `contact_process.cpp` | contact process in continuous time: survival, number of active sites, extinction times, shapes |
| `overlap.cpp` | geometric factor *H*<sub>A</sub> [Eq. (7)] of a start from the sampled shapes |
| `contact_snapshot.cpp` | the realization shown in Fig. 1(a) |
| `run.py` | runs the calls listed in `data/ancestor_clusters/cells.csv`, or repeats some of them |
| `estimators.py`, `analyze.py` | *S*<sub>1</sub>(*t*), *b*(*t*), μ, *D*, predicted extinction times, and all result files except those of the next four programs |
| `effective_seeds.py` | effective numbers of independent seeds, and the shift between the extinction times of the two starts at equal probability: `effective_seeds`, `quantile_shift` |
| `calibration_error.py` | sampling error of the calibrated *f* and *h* (Appendix A); uses only `data/` and the simulator |
| `equal_times.py` | mean activity and extinction probability of clustered starts at the same times, and the continuation of *S*<sub>1</sub>(*t*): `equal_times`, `survival_tail` |
| `assumptions.py` | how far the assumptions of the predictions hold: `late_form`, `area_law_clusters`, `area_law_limit`, `slope_choices`, `average_in_exponent`, `gap_sampling` |
| `figure_values.py` | values shown in Figs. 1, 2, 4, 6, 8 and 9 |

```
python ancestor_clusters/tests/test_ancestor_clusters.py         # tests, a few seconds
python ancestor_clusters/tests/test_effective_seeds.py           # tests of effective_seeds.py, a few seconds
python ancestor_clusters/run.py check K1-cp-0.3 P2-match-base    # repeats original calls whose name starts with one of these texts
OMP_NUM_THREADS=16 bash ancestor_clusters/run.sh smoke           # every call with very few runs, about 5 minutes
OMP_NUM_THREADS=64 bash ancestor_clusters/run.sh main            # simulations about 6.5 hours with 64 threads, then the analysis (about 20 minutes)
```

The analysis also reads the arrays of groups `M`, `S` and `G` of `timing_scope/` and of group `D` of `calibrated_equal/`, so `bash timing_scope/run.sh main M S G` and `bash calibrated_equal/run.sh main D` must have been run before, after `bash build.sh`. Their outputs are read from `timing_scope/out` and `calibrated_equal/out`, or from the folders named by `TIMING_OUTPUT_DIR` and `CALIBRATED_OUTPUT_DIR`, each of which contains `main/`. `run.sh main` adds the six calls of the main experiment for LOSS at matched extinction time (kept in `raw/`). About 6 GB of disk space are needed. `OMP_NUM_THREADS` is the number of threads.

`data/ancestor_clusters/cells.csv` lists every call: program, arguments with the seed, seconds, and the SHA-256 of the output. For the contact process the hash covers the counts but not the extinction times, which are floating-point numbers whose last digits can depend on the compiler. If an output differs, `run.py main` completes the other calls and ends with exit code 1.

| Cells | Simulations |
|---|---|
| `P1-<case>`; `C1-<epsilon>` | one active site: carrier model; contact process |
| `P2-<case>-<L>`; `C2-<epsilon>-<L>`, `K2-<epsilon>-<L>` | fully active lattice: carrier model; contact process |
| `P1d-<case>` | dual process of one site, distribution of *N* at seven times |
| `K1-<case>-<mu t>` | shapes of about 5,000 ancestor clusters at μ*t* ≈ 1, 1.5, 2, 3, 4, 5, 6 |
| `K4-base-OR-<t>` | about 10<sup>6</sup> dual sets for each predicted square of Fig. 6(a), at the adoption probability of the measured runs (`M-base-160-OR`) |
| `P3-<case>-<L>-<k>`; `C3-<epsilon>-<dilute or dense>-<k>-<start>`, `K3-<epsilon>-<k>-<start>` | clustered and random starts: carrier model; contact process |
| `T1-<case>`; `T2-<case>-<L>` | for the comparison at equal times: one active site; fully active lattice |
| `T3-<case>-<k>`; `T4-<case>-<k>-<u>` | for the same comparison: clustered starts; at least 100,000 dual sets at the time at which about the fraction `u` of the contagions has ended (`-part1`, `-part2`: further runs) |

The times and lattice sizes of the comparison at equal times are listed in `data/ancestor_clusters/equal_times.csv`: `time_index` counts the recorded times (steps of 0.05 in the contact process, 1 in the carrier model), and `L_b` is the lattice that gives *b*(*t*). They follow from the clustered runs behind Table VII and the fully active lattices `C2`, `P2`, not from the runs of the comparison. To repeat it alone: `python ancestor_clusters/run.py main T1 T2 T3 T4 C1-0.15 C2-0.15- P1-fixed-base-OR P2-fixed-base-OR-`, then `python ancestor_clusters/equal_times.py`; the last four prefixes select the runs behind the fits of `survival_tail`. Keep the default output folder of `equal_times.py` or name a new one: `--out data/ancestor_clusters` would replace this list of times by the result table of the same name.

A case is a model with its parameters: `cp-<epsilon>` (contact process), `match-<setting>-<rule>` (adoption probability matched for L = 320), `match160-<setting>-<rule>` (OR and LOSS, matched for L = 160; used for the L = 160 rows of `no_fit`), `fixed-base-OR` and `fixed-base-XOR` (β = 0.042534 and 0.049934, as in Fig. 14), and `eps<epsilon>-base-OR`. The four cases `eps*` enter `laws` and `area_law` only.

`results/ancestor_clusters/` holds:

| File | Content |
|---|---|
| `laws` | per case: `mu`, `C1`; `D` from Eq. (D1); `DS`, the late value of ln[*S*<sub>1</sub>(*t*)/*b*(*t*)]; their changes between the two halves of the window (`_drift`); `ln_m`, logarithm of the mean number of active sites of a surviving run; window in units of 1/μ (`mu_t_from`, `mu_t_to`) |
| `area_law` | relative difference of *b*(*t*) between two lattice sizes over the times at which both can be used |
| `ancestor_clusters`, `ancestor_sizes` | ln E[*N*] and *D*<sub>ρ</sub> at 1% density (`D_1percent`) at the stored times; distribution of *N* at the time marked `representative` |
| `checks` | duality: largest \|z\| over the times after zero with more than 1,000 surviving runs. Contact process: survival from one site against the density of the fully active lattice. Carrier model: survival and mean size of the dual set against the density of the fully active lattice and the mean number of active sites from one site |
| `pairs` | clustered and random starts at fixed parameters: E[*T*], *y*, μ Δ*T* (`mudT`), late deficit (`Lam`), variance of *T* relative to the Gumbel distribution (`gumbel_C`, `gumbel_R`), E[*T*<sub>ind</sub>] (`T_ind`), and its excess over E[*T*<sub>R</sub>]: `gap` = μ(E[*T*<sub>ind</sub>] − E[*T*<sub>R</sub>]), `gap_predicted` the corresponding difference of the values of *D*<sub>ρ</sub>, and `gap_percent` = 100(E[*T*<sub>ind</sub>]/E[*T*<sub>R</sub>] − 1) |
| `no_fit` | predictions without an adjusted constant for 55 starts: `mudT_pred`, `y_pred` with the reference `ref`; `diff`: measured minus predicted μ Δ*T*; `diff_both`: the same if E[*T*<sub>R</sub>] is predicted as well; `H_over_k`: *H*<sub>A</sub>/*k* at μ*t* ≈ 5; `early`: number of ancestor clusters met at the first time at which *b*(*t*) is known; `forced`: largest error, in units of 1/μ, from setting survival to one before that time |
| `effective_seeds` | one row for each of 27 pairs of starts at low density (`series`: `number` at ε ≈ 0.15, `distance` for the contact process at four other distances). The next table explains the columns |
| `quantile_shift` | the same starts at 21 probabilities `u`: times `t_C`, `t_R` by which this fraction of the runs is extinct; `shift` = μ(*t*<sub>R</sub> − *t*<sub>C</sub>) and `shift_pred`; `shift_independent`: predicted shift with *k* independent seeds as the random start; `gap_random`: μ times the time by which the random start falls short of *k* independent seeds; effective numbers `k_eff`, `k_eff_pred` (clustered) and `k_eff_random`. Predictions are empty where *b*(*t*) is not known |
| `xor_size` | prediction for XOR with the geometric factor of OR, and the measured values |
| `contact_distance`, `distance_fits`, `contact_other_distances` | *D* of the contact process against ε, its slope with ln(1/ε), and starts at ε = 0.08 and 0.30 |
| `rules_no_cluster`, `rule_pairs` | the seven rules at L = 320: *D*, measured and predicted *y*, contrasts of XOR with each rule (`contrast*`), and all 63 pairs. The errors `y_pred_se` and `contrast_pred_se` hold for the given measured E[*T*<sub>R</sub>]. The root-mean-square error quoted in the paper, 0.5, is that of the contrasts of XOR with the other rule; with every pair oriented as in Fig. 8(c) it is 0.55 instead of 0.54 |
| `early_identity` | log ratio of the numbers of active sites, measured and predicted from Eq. (18). `predicted_se` comes from the paired values of the two geometric factors on the same dual sets |
| `calibration_error` | standard error that the sampling error of *f* and *h* adds to the contrasts of XOR. `calibration_se_percent` is 100 times the standard error of the logarithm of the ratio of effects (absolute slope of ln *y* with the parameter times `parameter_se`); `contrast_percent` is on the scale of the ratio itself |
| `conditions` | *D*, *y* and extinction times of the seven rules in the three settings |
| `equal_times` | clustered starts (`k`, `L`) at 50 times `t` at which about the fraction `u` of the contagions has ended: fraction extinct (`extinct`), `H_over_k` and `mean_N` of the dual sets of that time, `S1`; `activity_ratio` = *n*<sub>C</sub>/(ρ<sub>full</sub> *H*<sub>C</sub>), Eq. (18), with the standard error of its logarithm and `z`; `exponent_ratio` = −ln P(*T*<sub>C</sub> ≤ *t*)/(*b* *H*<sub>C</sub>), Eq. (8); `difference` = P(*T*<sub>C</sub> ≤ *t*) − exp(−*b* *H*<sub>C</sub>); `difference_without_edge`: the same with *k* in place of *H*<sub>C</sub>. The last three are empty where no lattice size gives *b*(*t*). Their errors come from 10,000 resamples |
| `survival_tail` | *C*<sub>1</sub>e<sup>−μ*t*</sup> of the fit divided by *S*<sub>1</sub>(*t*) from more runs, from the last time of the fit window to three decay times later |
| `late_form` | contrasts `a:b` of the 63 pairs of rules, measured, predicted, and predicted with *b*(*t*) replaced by *S*<sub>1</sub>(*t*)e<sup>−*D*</sup>; `dD`: difference of *D*, whose sign alone orders the rules. In a pair with XOR, XOR is `a` |
| `area_law_clusters`, `area_law_limit` | `ratio` = −ln P(*T*<sub>C</sub> ≤ *t*)/[*k* *b*(*t*)] at the median extinction time, OR and XOR; its limit for large *k* from a line in 1/√*k* through the sizes from `smallest_k` up |
| `slope_choices` | slope of *D* with ln(1/ε), with and without the term linear in ε, for other weights, fit windows, sets of points and values of the critical point |
| `average_in_exponent` | OR in base: coefficient of variation of *H*<sub>A</sub> between starts of one type at μ*t* ≈ 4 (`variation_of_H`), and the largest change of the predicted probability if the exponential instead of *H*<sub>A</sub> is averaged, to second order and directly over 200 starts |
| `gap_sampling` | largest difference between P(*T*<sub>C</sub> ≤ *t*) and the law of `k_eff` independent seeds, *k* = 16,384; median and 95% quantile of this difference if the two laws are equal and only the sampling differs, and the share of such samples with a difference at least as large |

Columns of `effective_seeds` (the range of *u* is 5% to 95%):

| Column | Meaning |
|---|---|
| `k_eff`, `k_eff_pred` | effective number of independent seeds of the clustered start, Eq. (4), at the median extinction time, measured and predicted from Eq. (8) |
| `k_eff_min`, `k_eff_max`, `ln_k_eff_deviation` | its range over *u*, and the largest absolute value of ln[*k*<sub>eff</sub>(*u*)/*k*<sub>eff</sub>(1/2)] |
| `k_over_mean_N` | limit *k*/E[*N*], calculated as *k* e<sup>−`DS`</sup> with `DS` the late value of ln[*S*<sub>1</sub>/*b*] (listed in `laws`, except for the four other distances of the contact process). The mean size quoted for an ancestor cluster is e<sup>`D`</sup>; the mean in Fig. 2(a) is that of the sampled clusters. For the two cases of Fig. 2(a) the three estimates of ln E[*N*] agree within 0.03. For XOR, which has no ancestor clusters, the column holds *k* e<sup>−`DS`</sup> as a number of the same kind |
| `random_over_k`, `random_over_k_pred` | effective number of the random start divided by *k*: measured at the median, and the predicted factor *H*<sub>A</sub>/(*k* E[*N*]) for random sites at μ*t* ≈ 6 |
| `largest_gap`, `largest_gap_upper`, `largest_gap_k` | largest difference between P(*T*<sub>C</sub> ≤ *t*) and the distribution for `k_eff` independent seeds; the same plus the 95% quantile of its largest deviation in the resamples; largest difference from the distribution for all *k* seeds |
| `mean_shift`, `mean_shift_pred`, `mean_shift_pred_independent` | μ Δ*T* measured, predicted for both starts, and predicted with *k* independent seeds as the random start |
| `shift_deviation`, `shift_deviation_at` | largest departure of the shift at equal probability from `mean_shift`, and the *u* at which it is found |
| `shift_rise`, `shift_rise_pred` | shift at *u* = 0.9 minus shift at *u* = 0.1 |
| `shift_difference`, `shape_difference` | largest difference between measured and predicted shift; the same after the shift of the mean is subtracted from both |
| `first_known_u` | predicted probability of extinction at the first time at which *b*(*t*) is known |
| `clusters_of_OR` | True for XOR, for which the geometric factor of OR is used |
| columns ending in `_95` | 95% quantile of the largest deviation of the resamples from the estimate |

The tables are stored with six to ten significant digits; a recalculation agrees with them to that precision, not byte by byte.

Unless noted here, columns ending in `_se` are standard errors from 2,000 resamples of the 100 batches of runs; for predictions they include the scatter between the sampled ancestor clusters. Other methods: `slope_se` in `distance_fits` and `slope_choices` (covariance of the fit, or propagated errors for local slopes), `predicted_se` in `early_identity` (paired values), `equal_times` (delta method for `ln_activity_ratio_se`, 10,000 resamples otherwise), `ratio_se` in `survival_tail` (inverse square root of the number of survivors), and `calibration_error` (see `calibration_error.py`).

## Starts of equal perimeter

`equal_perimeter/` compares, in the contact process at ε = 0.15 on a lattice with *L* = 640, connected starts of 256 sites that share their perimeter, their bounding rectangle and the numbers of active nearest neighbors of all active and all inactive sites (Sec. IV D, Appendix D, Table VII). They are combs with a base of 32 × 2 sites and four teeth of 2 × 24 sites; `U`, `C6`, `C4`, `V` and `W` have the gaps 8, 8, 8; 6, 6, 12; 4, 4, 16; 2, 2, 20 and 2, 20, 2 between the teeth, `Vp` is the mirror image of `V`, and `S` is a square of 16 × 16 sites. For two starts at the same time, Eq. (8) gives *g*(*F*<sub>A</sub>) − *g*(*F*<sub>U</sub>) = ln(*H*<sub>A</sub>/*H*<sub>U</sub>) with *g*(*F*) = ln(−ln *F*) and *F* the probability of extinction; the left-hand side is measured in 4,000,000 runs from each start, the right-hand side in 40,000,000 separate runs from single sites, of which up to 200,000 surviving dual sets are used at each of the times 4, 8, ..., 96.

| Program | Content |
|---|---|
| `shapes.cpp` | contact process from a listed set of sites (mode `direct`), and from one site with the overlap numbers of listed starts (mode `dual`); the same events and random numbers as `ancestor_clusters/contact_process.cpp` |
| `geometry.py` | the seven starts, with asserts of what they share |
| `design.py`, `run.py` | seeds, sizes and arguments of the eight simulator calls; runs them |
| `readers.py`, `analyze.py` | readers of the outputs; all result files |

```
bash equal_perimeter/run.sh test                             # tests, about 10 seconds; SLOW=1 adds statistical tests (about 2 minutes with 8 threads)
OMP_NUM_THREADS=8 bash equal_perimeter/run.sh smoke          # the eight calls with 1/100 of the runs and other seeds, then the analysis; about 10 seconds
OMP_NUM_THREADS=64 bash equal_perimeter/run.sh main          # the simulations, about one minute with 64 threads, then the analysis (a few minutes)
```

`run.sh` compiles the programs if they are missing. The outputs are written to `equal_perimeter/out/`, or to the folder named by `EQUAL_PERIMETER_OUTPUT_DIR`, and the tables to `out/<stage>/results/`. `data/equal_perimeter/cells.csv` lists the eight calls of the stage `main` with their arguments, the seed, and the SHA-256 of the output; the outputs themselves (226 MB) are not included. For a start the hash covers the counts but not the extinction times at the end of the file, which are floating-point numbers whose last digits can depend on the compiler. `run.py main` does not repeat a stored output with the listed hash and ends with exit code 1 if an output differs.

The effective numbers of seeds use *b*(*t*) and *S*<sub>1</sub>(*t*) of the case `cp-0.15` of `ancestor_clusters/`, exactly as `ancestor_clusters/effective_seeds.py` forms them, and therefore the outputs of its calls `C1-0.15` and `C2-0.15-*`. The stage `main` runs these five calls first (`python ancestor_clusters/run.py main C1-0.15 C2-0.15-`, about 20 seconds with 64 threads). Without them, as in the stage `smoke` of a new copy, `effective_seeds`, `exponent_ratio` and `S1_check` are not written. μ is read from `results/ancestor_clusters/laws.csv`.

`results/equal_perimeter/` holds:

| File | Content |
|---|---|
| `starts` | the seven starts: `sites`, `perimeter` (pairs of an active and an inactive nearest neighbor), bounding rectangle, numbers of active sites with 2, 3, 4 and of inactive sites with 1, 2 active nearest neighbors, and the first three time derivatives of the mean number of active sites at *t* = 0 |
| `overlap` | per start and time: *H*<sub>A</sub>(*t*) (`H`), the mean number of sites of a surviving dual set (`mean_K`), *S*<sub>1</sub>(*t*) of the dual sample (`S1`), the surviving runs (`active_runs`) and those used (`runs_used`) |
| `prediction` | `d_H` = ln(*H*<sub>A</sub>/*H*<sub>ref</sub>) for eight pairs of a start and a reference; `d_H_se_delta`: its error from the second moments of the dual sets, taken as independent |
| `contrasts`, `contrasts_t48` | the same pairs at every time, and at *t* = 48 alone: probabilities of extinction (`F_start`, `F_reference`), `d_F` = *g*(*F*<sub>A</sub>) − *g*(*F*<sub>ref</sub>), `d_H`, `D` = `d_F` − `d_H`, `rel` = e<sup>`D`</sup> − 1, `R` = `d_F`/`d_H` (given where `R_reported` is True: `d_H` at least five standard errors from zero), `d_S` = ln[(1 − *F*<sub>A</sub>)/(1 − *F*<sub>ref</sub>)] and `D_S` = `d_S` − `d_H`, which would vanish if the probability of survival were proportional to *H*<sub>A</sub>, `P` = *F*<sub>A</sub> − *F*<sub>ref</sub><sup>exp(`d_H`)</sup>, `ln_n` = logarithm of the ratio of the mean numbers of active sites and `I` = `ln_n` − `d_H`, which is zero by Eq. (18). `in_bands`: the times 24 to 72 |
| `bands` | per set of pairs and quantity: the largest absolute value over the times 24 to 72 (`largest`, at `at`), and the 95% quantile `q95` of the largest deviation of the resamples from the values, simultaneous for the cells of the set |
| `identity` | mean number of active sites of each start against *S*<sub>1</sub>(*t*) *H*<sub>A</sub>(*t*) of the dual sample, Eq. (18) |
| `mean_times` | seed, mean, median and largest extinction time of each start |
| `transfer` | μ(E[*T*<sub>U</sub>] − E[*T*<sub>A</sub>]) measured, and predicted from the measured distribution of `U` raised to the power *H*<sub>A</sub>/*H*<sub>U</sub>; `gain_of_maximum`, `largest_drop`, `part_after_96`, `finer_grid_minus_this`: sizes of the numerical steps of this prediction |
| `effective_seeds` | median extinction time and effective number of seeds, Eq. (4), measured (`t_half`, `k_eff`) and predicted from exp[−*b*(*t*) *H*<sub>A</sub>(*t*)] (`t_half_pred`, `k_eff_pred`); `ln_ratio` = ln(`k_eff`/`k_eff_pred`). Both numbers use the same *S*<sub>1</sub>, so their errors are correlated |
| `exponent_ratio` | `ln_ratio` = ln{−ln *F*<sub>A</sub>/[*b*(*t*) *H*<sub>A</sub>(*t*)]} at every time from the first at which *b*(*t*) is known (`b_known`); `b_continued`: *b*(*t*) taken as its late form |
| `S1_check` | *S*<sub>1</sub>(*t*) of the dual sample against that of `ancestor_clusters/` (`S1_stored`, from *L* = 512 and interpolated in time) |

Columns ending in `_se`, `_lo` and `_hi` are standard errors and pointwise 95% percentile intervals from 2,000 resamples of the 100 batches of runs; the dual sample and each start have their own batch weights. A column ending in `_valid` counts the resamples in which the quantity is defined, and an error is given only if it is defined in all of them.

## License and citation

The MIT License (`LICENSE`) covers the code and also the data and results in this repository (`data/`, `results/`, `config/`, `examples/`): you may use, change and redistribute them if the license text is kept. The repository contains simulation records, derived results and experiment settings; no third-party data are included. Please cite the article and this repository (`CITATION.cff`).

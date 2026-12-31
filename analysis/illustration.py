"""Values shown in Fig. 3, Fig. 12(a), Fig. 12(b) and Fig. 17(a), and the conditions of the example runs of Fig. 3(a).

Fig. 3(a)  One pair of runs (OR, base, L = 64, eps = 0.15): among 4,000 pairs, the pair with the smallest sum of squared relative deviations
           of its two extinction times from the two mean extinction times. Sites are given as row and column; site number = row * L + column, both counted from 0, with periodic
           boundaries.
Fig. 3(c)  An example walk, whose sites v_0..v_6 are active or not as listed in the configuration, and the probability that the packet
           is contaminated at each hop.
Fig. 17(a)  Shares of first-step arrivals by number of active departures, base, L = 160.
Fig. 12(a), (b)  Base, L = 160. Rows "line": mean extinction time of the random start and placement effect at the eight distances of the
           main experiment, with the estimated critical points. Rows "large symbol": the three runs joined by the arrows, which belong
           to the timing-and-scope experiment (results/timing_scope/cells.csv) and not to the main comparison: OR and XOR at matched
           extinction time (cells M-base-160-OR, M-base-160-XOR) and XOR at the adoption probability of OR (W-base-XOR@OR). The two
           symbols at fixed beta have the same beta. tau_target is the horizontal line of Fig. 12(a)."""
import io

import numpy as np
import pandas as pd

import cells as D
import estimators as E
import main_experiment as M
from common import CONFIG, MAIN_RULES, RESULTS, need, simulate

I = CONFIG["illustration"]


def example_runs():
    """Conditions of the drawn pair of runs, and the active sites at the drawn steps."""
    beta = (1 - M.EPS) * E.critical_points("base")["OR"]["center"]
    call = dict(L=I["L"], rule="OR", parameter=0, beta=beta, k=I["k"], steps=100000, seed=I["seed"])
    d = pd.read_csv(io.BytesIO(simulate("base", dict(call, mode="extinction", runs=I["runs"]))))
    T = d.pivot(index="run", columns="arm", values="T")
    pair = int(((T / T.mean() - 1) ** 2).sum(axis=1).idxmin())
    s = pd.read_csv(io.BytesIO(simulate("base", dict(call, mode="snapshot", runs=pair))))
    need(all(s[s.arm == a].t.max() + 1 == T.loc[pair, a] for a in "CR"), "the example runs differ from their extinction times")
    conditions = [dict(start=a, rule="OR", setting="base", epsilon=M.EPS, beta=beta, L=I["L"], initially_active=I["k"], seed=I["seed"], pair=pair, stream=2 * pair + i,
                       extinction_time=int(T.loc[pair, a]), pairs=I["runs"], mean_extinction_time=float(T[a].mean())) for i, a in enumerate("CR")]
    s = s[s.t.isin(I["steps_shown"])]
    return conditions, [dict(start=a, step=t, row=v // I["L"], column=v % I["L"]) for a, t, v in s.itertuples(index=False)]


def example_walk():
    active, rows, since = I["walk_active"], [], 0
    f, h, c = D.main_parameter("base", "FADE"), D.main_parameter("base", "COIN"), D.main_parameter("base", "LOSS")
    for j in range(1, len(active)):
        n = sum(active[:j])
        since = 1 if active[j - 1] else since + 1
        rows.append(dict(hop=j, site_active=active[j], active_departures=n, OR=float(n > 0), XOR=float(n % 2), COIN=1.0 if n == 1 else h, FADE=(1 - f) ** (n - 1), LOSS=(1 - c) ** since))
    return rows


SYMBOLS = [("OR at matched extinction time", "OR", "M-base-160-OR", "M-base-160-OR"), ("XOR at the adoption probability of OR", "XOR", "W-base-XOR@OR", "M-base-160-OR"),
           ("XOR at matched extinction time", "XOR", "M-base-160-XOR", "M-base-160-XOR")]


def lines_and_symbols():
    out = []
    c = pd.read_csv(RESULTS / "timing_scope" / "cells.csv", low_memory=False).set_index("cell")
    target = float(c.tau_target["M-base-160-OR"])
    need(abs(target - D.discount_target("base", 160)) < 1e-9 and c.tau_target["M-base-160-XOR"] == target, "target of the runs at matched extinction time")
    for r in MAIN_RULES:
        center = E.critical_points("base")[r]["center"]
        out += [dict(series="line", rule=r, label=f"epsilon = {e:g}", cell=None, epsilon=e, beta=v["beta"], tau=v["tau"], y=v["y"], beta_c=center, tau_target=target) for e, v in M.grid("base", r, 160).items()]
    for label, r, cell, rate in SYMBOLS:
        center = E.critical_points("base")[r]["center"]
        need(cell == rate or not np.isfinite(c.beta[cell]), "the run at fixed beta has its own beta")
        beta = float(c.beta[rate])
        out.append(dict(series="large symbol", rule=r, label=label, cell=cell, epsilon=1 - beta / center, beta=beta, tau=float(c.TR_steps[cell]), y=float(c.y[cell]), beta_c=center, tau_target=target))
    return out


def values():
    runs, sites = example_runs()
    shares = [dict(start=a, departures=n, share_percent=100 * x) for a, v in M.first_step_shares("base", 160).items() for n, x in enumerate(v, 1)]
    return {"fig3a_runs": runs, "fig3a_active_sites": sites, "fig3c_contamination": example_walk(), "fig17a_first_step_shares": shares, "fig12ab_lines_and_symbols": lines_and_symbols()}

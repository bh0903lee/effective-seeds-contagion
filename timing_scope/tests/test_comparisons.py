"""python timing_scope/tests/test_comparisons.py   Every comparison summary against a second calculation from the raw cells (own formulas and loops, jackknife errors).
1. Synthetic cells: every simulator call of the stage is replaced by an artificial decay with known, clearly different parameters, so that
   wrong references, windows, units of the error, allowances or cell names change the summaries. 2. The smoke cells, if all of them exist and were made by the present simulator. Values agree within the tolerances set in check()."""

import hashlib, json, os, re, sys, tempfile, shutil
from math import ceil, floor, hypot, isfinite, log, nan, sqrt
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm, t as student

if not __debug__:
    sys.exit("run without python -O: the checks use assert")
P = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P))
real_out = Path(os.environ.get("OUTPUT_DIR", P / "out"))
tmp = Path(tempfile.mkdtemp(prefix="comparisons"))
os.environ["OUTPUT_DIR"] = str(tmp)
import analyze as A, drive as D
from common import Ctx, Missing
from scipy.stats import norm

TARGET = {}
for s in ("base", "long", "slow"):
    d = pd.read_csv(P.parent / "config" / "matched_rates.csv")
    for _, r in d[d.setting == s].iterrows():
        TARGET[s, int(r.L), r["rule"]] = r.target


class Second:

    def __init__(self, raw):
        self.raw = raw
        self.mem = {}
        self.sl = {}

    def orlife(self, L, k):
        T = self.raw(f"S-{L}-{k}-OR")["T"][:, 1]
        return (T.mean(), T.std(ddof=1) / len(T) ** 0.5)

    def tau(self, k):
        p = k.split("-")
        return (
            TARGET[p[1], int(p[2]), p[3]]
            if p[0] == "M"
            else (
                TARGET[p[1], 160, "OR"]
                if p[0] == "W"
                else (
                    TARGET[p[1], int(p[2]), "COIN"]
                    if p[0] == "K"
                    else self.orlife(*((int(p[1]), int(p[2])) if p[0] == "S" else (320, 1024) if p[0] == "G" else (160, 256)))[0]
                )
            )
        )

    @staticmethod
    def stat(Ts, n, R, tu):
        a, b = (ceil(0.4 * tu), floor(0.8 * tu))
        C, X = Ts / R
        y = 1 - C / X
        w = n[:, a : b + 1]
        lB = log(w[1].sum() / w[0].sum()) if w[0].sum() > 0 else nan
        t = np.arange(a, b + 1)
        lam = -np.polyfit(t, np.log(w[1]), 1)[0] if (w[1] > 0).all() else nan
        return dict(
            TC=C,
            TR=X,
            dT=X - C,
            y=y,
            lny=log(y) if y > 0 else nan,
            lB=lB,
            llB=log(lB) if lB > 0 else nan,
            ltau=log(X),
            lam=lam,
            lamdT=lam * (X - C),
            llam=log(lam) if lam > 0 else nan,
            pred_y=lB / lam / X if lam > 0 else nan,
        )

    def batches(self, k, tu):
        d = self.raw(k)
        T = d["T"]
        N = len(T)
        Ts = np.array([[T[j::100, i].sum() for i in (0, 1)] for j in range(100)], float)
        n = d["traj"][:, :, 0].astype(float)
        short = int(tu) + 3 - n.shape[-1]
        return (Ts, np.concatenate([n, np.zeros((100, 2, max(short, 0)))], -1), N)

    def cell(self, k):
        if k not in self.mem:
            tu = self.tau(k)
            Ts, n, N = self.batches(k, tu)
            p = self.stat(Ts.sum(0), n.sum(0), N, tu)
            J = [self.stat(Ts.sum(0) - Ts[j], n.sum(0) - n[j], N * 0.99, tu) for j in range(100)]
            self.mem[k] = (
                p,
                {q: np.array([x[q] for x in J]) for q in p},
                [self.stat(Ts[j::20].sum(0), n[j::20].sum(0), N / 20, tu) for j in range(20)],
                tu,
            )
        return self.mem[k]

    def slope(self, k, q, graph=False):
        """Largest two-point slope next to the target among the rates simulated for this rule and condition."""
        if (k, graph) not in self.sl:
            g = k[0]
            r = k.split("-")[-1]
            tu = self.tau(k)
            src = f"S-160-256-{r}" if k.startswith("N-torus") else k
            ks = (
                [k] + [f"sens{(k[1:] if g == 'M' else '-' + k)}-{j}" for j in (0, 1)]
                if g in "MG"
                else [f"grid-{src}-{j}" for j in range(5)]
            )
            pts = []
            for x in ks:
                Ts, n, N = self.batches(x, tu)
                if graph:
                    v = [self.stat(Ts[j::20].sum(0), n[j::20].sum(0), N / 20, tu) for j in range(20)]
                    pts.append(dict({q_: np.mean([e[q_] for e in v]) for q_ in ("y", "lB")}, ltau=log(np.mean([e["TR"] for e in v]))))
                else:
                    pts.append(self.stat(Ts.sum(0), n.sum(0), N, tu))
            pts.sort(key=lambda p: p["ltau"])
            x = [p["ltau"] for p in pts]
            i = min(max(sum((v < log(tu) for v in x)), 1), len(x) - 1)
            use = range(max(0, i - 2), min(i + 1, len(x) - 1))
            self.sl[k, graph] = {
                q_: max((abs((pts[j + 1][q_] - pts[j][q_]) / (x[j + 1] - x[j])) for j in use))
                for q_ in ("y", "lB") + (() if graph else ("lny",))
            }
        return self.sl[k, graph][q]

    def allow(self, k, q, z, graph=False, tq=None):
        g, r = (k[0], k.split("-")[-1])
        if r == "OR" and (g in "SG" or k.startswith("N-torus")):
            return 0.0
        p, J, G, tu = self.cell(k)
        m, e = (
            self.orlife(*((320, 1024) if g == "G" else (160, 256) if g == "N" else map(int, k.split("-")[1:3]))) if g in "SGN" else (1, 0)
        )
        if graph:
            T = np.array([x["TR"] for x in G])
            return self.slope(k, q, True) * (abs(log(T.mean() / tu)) + tq * T.std(ddof=1) / 20**0.5 / T.mean() + z * e / m)
        return self.slope(k, q) * (abs(log(p["TR"] / tu)) + z * hypot(se(J["TR"]) / p["TR"], e / m))

    def inner(self, k):
        d = self.raw(k)
        p = k.split("-")
        n = 8 * (int(p[2]) ** 2 // 100 if p[0] in "MK" else int(p[2]) if p[0] == "S" else 1024 if p[0] == "G" else 256) * len(d["T"])
        return [d["start"][:, i, 1].sum() / n for i in (0, 1)]

    def curve(self, k):
        n = self.raw(k)["traj"].sum(0)[:, 0]
        return [log(n[1, t] / n[0, t]) if n[0, t] > 0 and n[1, t] > 0 else nan for t in range(n.shape[-1])]

    def strata(self, k):
        """Errors for fixed graphs: jackknife within each graph (five batches), squares added over the 20 graphs."""
        tu = self.tau(k)
        Ts, n, N = self.batches(k, tu)
        n = n[:, :, : int(tu) + 3]
        St, Sn = (Ts.sum(0), n.sum(0))
        v = dict(y=0.0, lB=0.0)
        for g in range(20):
            J = []
            for j in range(g, 100, 20):
                J.append(
                    self.stat(
                        St + (Ts[g::20].sum(0) - Ts[j]) * 1.25 - Ts[g::20].sum(0),
                        Sn + (n[g::20].sum(0) - n[j]) * 1.25 - n[g::20].sum(0),
                        N,
                        tu,
                    )
                )
            for q in v:
                x = np.array([e[q] for e in J])
                v[q] += 0.8 * ((x - x.mean()) ** 2).sum()
        return {q: e**0.5 for (q, e) in v.items()}


def se(j):
    return sqrt(0.99 * ((j - j.mean()) ** 2).sum())


def expected(name, r):
    """The two cells that a row must compare, from its labels only."""
    if name == "M_contrasts":
        a, b = r.pair.split("-")
        return (f"M-{r.setting}-{r.L}-{a}", f"M-{r.setting}-{r.L}-{b}")
    if name == "K_contrasts":
        return (f"K-{r.setting}-{r.L}-COINP", f"M-{r.setting}-{r.L}-COIN")
    if name == "S_contrasts":
        a, b = r.pair.split("-")
        return (f"S-{r.L}-{r.k}-{a}", f"S-{r.L}-{r.k}-{b}")
    if name == "G_contrasts":
        a, b = r.pair.split("-")
        return (f"G-{r.clusters}-{a}", f"G-{r.clusters}-{b}")
    if name == "N_contrasts":
        a, b = r.pair.split("-")
        return (f"N-{r.graph}-{a}", f"N-{r.graph}-{b}")
    if name == "S_one_rate":
        return (f"S-{r.L}-{r.k}-XORfix", f"S-{r.L}-{r.k}-OR")
    if name == "W_differences":
        at = "" if r.rate == "matched" else "@" + r.rate
        x = r["first" if r.reference.startswith("first") else "then"]
        return (
            f"W-{r.setting}-{r['first']}2{r.then}-s{r.step}{at}",
            f"M-{r.setting}-160-{x}" if r.rate in ("matched", x) else f"W-{r.setting}-{x}@{r.rate}",
        )


FAM = dict(M=18, W=48, S=27, G=12, N=8, K=6)
NEAR = ("W-base-OR@XOR", "W-base-XOR2OR-s10@XOR")
ROWS = dict(
    M_contrasts=18 * 6,
    W_differences=2 * 5 * 40,
    S_contrasts=27 * 5,
    G_contrasts=12 * 5,
    N_contrasts=8 * 5,
    K_contrasts=6 * 6,
    W_rule_and_rate=25,
    S_size=5 * 12 * 3,
    S_one_rate=9 * 7,
)


def check(T, X, strong):
    detected = set()
    for name, n in ROWS.items():
        d = T[name]
        assert len(d) == n and (d.status == "complete").all(), (name, len(d))
        z = norm.ppf(1 - 0.025 / FAM[name[0]]) if name not in ("S_size", "S_one_rate") else norm.ppf(0.975)
        for _, r in d.iterrows():
            e = expected(name, r)
            assert e is None or (r.a, r.b) == e, (name, r.a, r.b, e)
            a, b = (X.cell(r.a), X.cell(r.b))
            q = r.quantity
            graph = name == "N_contrasts" and "torus" not in r.a
            prim = q in (("lny", "lB") if name[0] in "MK" else ("y", "lB"))
            hasallow = (
                prim and name[0] != "W" and (name not in ("S_size", "S_one_rate")) or (name in ("M_contrasts", "K_contrasts") and q == "y")
            )
            if graph:
                v = np.array([x[q] - y[q] for (x, y) in zip(a[2], b[2])])
                D_ = v.mean()
                s = v.std(ddof=1) / 20**0.5
                zz = student.ppf(1 - 0.025 / 8, 19)
            else:
                D_ = a[0][q] - b[0][q]
                s = hypot(se(a[1][q]), se(b[1][q]))
                zz = z
            if not isfinite(D_):
                assert not isfinite(r.difference) and r.classification in ("undefined", "not used")
                continue
            al = X.allow(r.a, q, z, graph, zz) + X.allow(r.b, q, z, graph, zz) if hasallow else 0.0
            big = max(1, abs(a[0][q]))
            assert abs(D_ - r.difference) < 1e-08 * big, (name, r.a, q, D_, r.difference)
            assert abs(r.z - zz) < 1e-09
            assert abs(al - r.allowance) <= (1e-09 if graph else 0.12) * al + 1e-12, (name, r.a, q, al, r.allowance)
            assert s < 1e-12 or abs(r.se / s - 1) < (1e-09 if graph else 0.3), (name, r.a, q, r.se, s)
            h = r.z * r.se + r.allowance
            assert abs(r.low - (D_ - h)) < 1e-08 * big and abs(r.high - (D_ + h)) < 1e-08 * big
            used = name != "W_rule_and_rate" or q == "lB"
            if name == "W_differences" and q != "lB" and any((k in NEAR for k in (r.a, r.b))):
                used = False
            c = "not used" if not used else "not detected" if r.low <= 0 <= r.high else None
            assert r.classification == c if c else r.classification not in ("not used", "not detected", "undefined"), (name, dict(r))
            if used and c is None:
                assert (r.classification in ("same direction", "higher", "COIN-permanent larger")) == (D_ > 0)
                detected.add(name)
            if q == "y":
                assert abs(r.difference_pp - 100 * D_) < 1e-06
            if q == "lny":
                assert abs(r.ratio_a_over_b - a[0]["y"] / b[0]["y"]) < 1e-09
    c = T["counts"]
    assert c.comparisons.tolist() == [18, 18, 48, 48, 27, 27, 12, 12, 8, 8, 6, 6]
    f = T["W_position"]
    assert len(f) == 78
    k = 0
    for _, r in f.iterrows():
        at = "" if r.rate == "matched" else "@" + r.rate
        ctl = lambda x: f"M-{r.setting}-160-{x}" if r.rate in ("matched", x) else f"W-{r.setting}-{x}@{r.rate}"
        q = r.quantity
        x, a, b = (X.cell(c)[0][q] for c in (f"W-{r.setting}-{r['first']}2{r.then}-s{r.step}{at}", ctl(r["first"]), ctl(r.then)))
        assert abs(r.gap_first_minus_second - (a - b)) < 1e-08
        if isfinite(r.position):
            k += 1
            assert abs(r.position - (x - b) / (a - b)) < 1e-06
        else:
            assert abs(a - b) <= 5.5 * r.gap_se
    assert k > 20 or not strong
    d = T["W_differences"]
    w = T["W_settled_step"]
    late = 0
    for _, r in w.iterrows():
        g = d[
            (d.kind == "primary")
            & (d.setting == r.setting)
            & (d["first"] == r["first"])
            & (d.then == r.then)
            & (d.quantity == r.quantity)
            & (d.reference == "first rule throughout")
        ]
        step = nan
        for s in sorted(g.step)[::-1]:
            if g[g.step == s].classification.iloc[0] != "not detected":
                break
            step = s
        assert step == r.no_detected_difference_from_step or not (isfinite(step) or isfinite(r.no_detected_difference_from_step))
        late += step > 10
    assert late or not strong
    for _, r in T["G_six_points"].iterrows():
        v = [X.cell(f"S-320-1024-{r.rule}")[0][r.quantity]] + [X.cell(f"G-{M}-{r.rule}")[0][r.quantity] for M in (4, 16, 64, 256)] + [0]
        assert np.allclose([r[f"M{M}"] for M in (1, 4, 16, 64, 256, 1024)], v, atol=1e-09) and r.decreasing_at_all_six_points == all(
            (x > y for (x, y) in zip(v, v[1:]))
        )
    for _, r in T["N_types"].iterrows():
        v = X.cell(f"N-{r.graph}-{r.rule}")
        if r.graph != "torus":
            for q in ("y", "lB"):
                x = np.array([e[q] for e in v[2]])
                assert (
                    abs(r[q + "_graph_mean"] - x.mean()) < 1e-09
                    and abs(r[q + "_graph_mean_se"] - x.std(ddof=1) / 20**0.5) < 1e-09
                    and (abs(r[q + "_graph_sd"] - x.std(ddof=1)) < 1e-09)
                )
            for q, e in X.strata(f"N-{r.graph}-{r.rule}").items():
                assert abs(r[q + "_pooled_se"] / e - 1) < 0.15 or not strong, (r.graph, r.rule, q, r[q + "_pooled_se"], e)
        for q in ("y", "lB"):
            assert abs(r[q + "_pooled"] - v[0][q]) < 1e-09
        if r.graph == "torus":
            assert abs(r.y_pooled_se / se(v[1]["y"]) - 1) < 0.3
        assert np.allclose([r.inner_share_C, r.inner_share_R], X.inner(f"N-{r.graph}-{r.rule}"), atol=1e-12)
    for _, r in T["N_beside_G"].iterrows():
        if r.point.startswith("M=1024"):
            assert r.y == r.lB == r.y_se == 0 and abs(r.inner_share - X.inner(f"S-320-1024-{r.rule}")[1]) < 1e-12
            continue
        key = (f"S-320-1024-{r.rule}" if r.point == "M=1" else f"G-{r.point[2:]}-{r.rule}") if r.group == "G" else f"N-{r.point}-{r.rule}"
        v = X.cell(key)
        assert abs(r.inner_share - X.inner(key)[0]) < 1e-12
        if r.group == "N" and r.point != "torus":
            x = np.array([e["y"] for e in v[2]])
            assert (
                abs(r.y - x.mean()) < 1e-09 and abs(r.y_se - x.std(ddof=1) / 20**0.5) < 1e-09 and (r.estimate_from == "mean over 20 graphs")
            )
        else:
            assert abs(r.y - v[0]["y"]) < 1e-09 and abs(r.y_se / se(v[1]["y"]) - 1) < 0.3
    for _, r in T["M_log_terms"].iterrows():
        a, b = (X.cell(f"M-{r.setting}-{r.L}-{x}")[0] for x in r.pair.split("-"))
        v = [a["lny"] - b["lny"], a["llB"] - b["llB"], b["llam"] - a["llam"], b["ltau"] - a["ltau"]]
        if all(map(isfinite, v)):
            ja, jb = (X.cell(f"M-{r.setting}-{r.L}-{x}")[1] for x in r.pair.split("-"))
            for c, q in (("dln_y", "lny"), ("dln_ln1B", "llB"), ("minus_dln_tau", "ltau"), ("minus_dln_lambda", "llam")):
                e = hypot(se(ja[q]), se(jb[q]))
                assert not isfinite(e) or e < 1e-09 or (not strong and (not isfinite(r[c + "_se"]))) or (abs(r[c + "_se"] / e - 1) < 0.3), (
                    c,
                    r[c + "_se"],
                    e,
                )
            assert (
                np.allclose([r.dln_y, r.dln_ln1B, r.minus_dln_lambda, r.minus_dln_tau], v, atol=1e-08)
                and abs(r.dln_y - (r.dln_ln1B + r.minus_dln_lambda + r.minus_dln_tau + r.rest)) < 1e-09
            )
    for _, r in T["M_prediction_contrast"].iterrows():
        a, b = (X.cell(f"M-{r.setting}-{r.L}-{x}")[0] for x in r.pair.split("-"))
        assert abs(r.predicted_minus_observed - (a["pred_y"] - b["pred_y"] - (a["y"] - b["y"]))) < 1e-08
    for _, r in T["M_prediction_common"].iterrows():
        v = [X.cell(f"M-{r.setting}-{r.L}-{x}")[0] for x in ("OR", "XOR", "COIN", "FADE")]
        assert abs(r.predicted_over_observed - sum((x["pred_y"] for x in v)) / sum((x["y"] for x in v))) < 1e-08
    d = T["G_steps"]
    assert len(d) == 40
    for _, r in d.iterrows():
        k = lambda M: f"S-320-1024-{r.rule}" if M == 1 else f"G-{M}-{r.rule}"
        a = X.cell(k(r.M_from))
        b = X.cell(k(r.M_to)) if r.M_to < 1024 else None
        q = r.quantity
        D_ = a[0][q] - (b[0][q] if b else 0)
        e = hypot(se(a[1][q]), se(b[1][q]) if b else 0)
        assert (
            abs(r["drop"] - D_) < 1e-08
            and abs(r.se / e - 1) < 0.3
            and (abs(r.z - norm.ppf(1 - 0.025 / 20)) < 1e-09)
            and (abs(r.high - (D_ + r.z * r.se)) < 1e-08)
        )
    for _, r in T["M_prediction_common"].iterrows():
        L_ = [X.curve(f"M-{r.setting}-{r.L}-{x}") for x in ("OR", "XOR", "COIN", "FADE")]
        v = np.mean([X.cell(f"M-{r.setting}-{r.L}-{x}")[0]["lB"] for x in ("OR", "XOR", "COIN", "FADE")])
        tu = np.mean([X.tau(f"M-{r.setting}-{r.L}-{x}") for x in ("OR",)])
        for col, end in (("t_amp_common_steps", int(r.checked_to_step)), ("t_amp_common_window_steps", floor(0.8 * tu))):
            t = end + 1
            while t and abs(np.mean([c[t - 1] for c in L_]) - v) <= 0.05:
                t -= 1
            assert t == end + 1 and (not isfinite(r[col])) or r[col] == t, (col, r[col], t)
        assert r.window_end_step == floor(0.8 * tu)
    k = 0
    for name, src in (("M_difference_course", "M_contrasts"), ("S_difference_course", "S_contrasts")):
        cl = {(r.a, r.b, "lB" if r.quantity == "lB" else "y"): r.classification for (_, r) in T[src].iterrows() if r.role == "primary"}
        assert len(T[name]) == len(cl)
        for _, r in T[name].iterrows():
            fin = X.cell(r.a)[0][r.quantity] - X.cell(r.b)[0][r.quantity]
            assert abs(fin - r.final) < 1e-08 and r.final_classification == cl[r.a, r.b, r.quantity]
            if r.final_classification in ("not detected", "undefined"):
                assert r.reading == "not interpreted" and all((pd.isna(r[c]) for c in A.STEPS))
                continue
            assert r.reading == "first passage, not settling"
            if r.quantity == "lB":
                cum = [X.curve(c) for c in (r.a, r.b)]
                top = min(int(r.searched_to_step), floor(0.8 * X.cell(r.a)[3]))
            else:
                cum = []
                for c in (r.a, r.b):
                    d = X.raw(c)
                    n = d["traj"].sum(0)
                    v = [0.0]
                    for t in range(n.shape[-1]):
                        v.append(v[-1] + (n[1, 1, t] - n[0, 1, t]) / d["T"][:, 1].sum())
                    cum.append(v)
                top = max(map(len, cum)) - 1
            m = max(map(len, cum))
            cum = [c + [c[-1]] * (m - len(c)) for c in cum]
            D_ = [x - y for (x, y) in zip(*cum)]
            assert r.largest_share_searched_to_step == top
            for s in (50, 90):
                want = nan
                for t in range(1, int(r.searched_to_step) + 1):
                    if D_[t] / fin >= s / 100:
                        want = t - 1 + (s / 100 - D_[t - 1] / fin) / ((D_[t] - D_[t - 1]) / fin)
                        break
                got = r[f"first_step_{s}pct"]
                assert not isfinite(want) and (not isfinite(got)) or abs(want - got) < 1e-06, (r.a, r.b, r.quantity, want, got)
            best = max(range(top + 1), key=lambda t: D_[t] / fin)
            assert best == r.largest_share_step and abs(D_[best] / fin - r.largest_share) < 1e-09
            k += 1
    assert k > 10 or not strong
    c = T["cells"].set_index("cell")
    for key in c.index:
        assert np.allclose([c.inner_share_C[key], c.inner_share_R[key]], X.inner(key), atol=1e-09)
        p = X.cell(key)[0]
        assert (
            abs(c.TR_steps[key] - p["TR"]) < 1e-08 * p["TR"]
            and abs(c.y[key] - p["y"]) < 1e-09
            and (abs(c.lB[key] - p["lB"]) < 1e-08 or not isfinite(p["lB"]))
        )
    if strong:
        assert detected >= {"M_contrasts", "W_differences", "S_contrasts", "G_contrasts", "N_contrasts", "K_contrasts"}, detected


fits = {}


def number(*x):
    return int(hashlib.sha256(repr(x).encode()).hexdigest()[:12], 16) / 16**12


GR = np.array([number("graph", j) - 0.5 for j in range(20)])


def artificial(c):
    """An artificial cell: ln(1/B), lambda and the extinction times depend on the key, the rate and (group N) the graph."""
    key = c.key
    src = c.info.get("sens") or re.sub("^(grid|locate)-(.*)-\\d$", "\\2", key)
    r = np.random.default_rng(int(number("cell", key) * 1000000000.0))
    p = src.split("-")
    nb = 100
    Rn = 2000
    per = 20
    if p[0] == "W" and "2" in p[2]:
        a, b = p[2].split("2")
        rate = src.split("@")[1] if "@" in src else None
        s = int(re.search("s(\\d+)", p[3])[1])
        src = D.w_control(p[1], a, rate) if s >= 20 else src
    law = lambda name, lo, hi: lo + (hi - lo) * number(name, src)
    tau = c.info.get("tau") or 110 + c.info["L"] / 20 + c.info["k"] / 40
    shift = 1.0
    if "-OR" in src and p[0] in "SG":
        goal = 110 + (320 if p[0] == "G" else int(p[1])) / 20 + (1024 if p[0] == "G" else int(p[2])) / 40
    else:
        goal = tau * (1 + law("miss", -0.02, 0.02)) * (1.0 if p[0] != "W" else 1 + law("w", -0.2, 0.2))
        if src in fits and key != src:
            goal = tau * (c.info["beta"] / fits[src]["ref"]) ** 5
        elif key != src and key.startswith("sens"):
            goal *= (0.86, 1.16)[int(key[-1])]
    x = log(goal / tau)
    A_R = 100.0
    al = 0.14
    lB = law("lB", 1.2, 2.4) + law("dlB", 0.3, 0.9) * x
    lam = (log(al * A_R) + 0.577) / goal
    m = int(9 * goal)
    t = np.arange(m)
    tr = np.zeros((nb, 2, 6, m))
    T = np.zeros((Rn, 2), int)
    graph = p[0] == "N" and p[1] != "torus"
    rel = law("gr", 0.2, 0.5)
    for j in range(nb):
        g = GR[j % 20] * rel + 0.05 * (number(src, "own", j % 20) - 0.5) if graph else 0.0
        l = lam / (1 + 0.3 * g)
        for a in (0, 1):
            n = A_R * np.exp(-l * t) * (1.0 if a else np.exp(-lB * (1 + g) * (1 - np.exp(-t / law("rate", 4, 12)))))
            u = (np.arange(per) + r.random()) / per
            S = 1 - np.exp(-al * n)
            S[0] = 1
            k = (S[None] > u[:, None]).sum(1)
            T[j::nb, a] = np.minimum(k, m - 1)
            tr[j, a, 1] = (T[j::nb, a][:, None] > t).sum(0)
            tr[j, a, 0] = per * n * np.exp(0.04 * r.normal()) * (tr[:1, 0, 1, :] * 0 + 1)[0]
            tr[j, a, 0, 0] = per * 100
    tr[:, :, 2, :-1] = np.maximum(tr[:, :, 0, 1:] / 0.6 - tr[:, :, 0, :-1], 0)
    tr[:, :, 3] = 2 * tr[:, :, 2]
    tr[:, :, 4] = 1.2 * tr[:, :, 2]
    tr[:, :, 5] = 1.5 * tr[:, :, 2]
    tr = tr[..., : T.max() + 1]
    start = np.ones((nb, 2, 3), int) * per
    start[:, :, 1] = r.integers(1, 5000, (nb, 2))
    return dict(traj=tr, T=T, start=start)


store = {}
rates = {}


def load(self, c):
    if c.args is None:
        raise Missing(c.key)
    if c.key not in store:
        store[c.key] = artificial(c)
    return store[c.key]


def beta(self, key):
    if key not in rates:
        for f in D.k_fits(self) + D.s_fits(self) + (D.n_fits(self) if key[0] == "N" else []):
            fits[f["key"]] = f
        rates[key] = nan
        rates[key] = D.match(self, fits[key], self.load)[0]
    return rates[key]


keep = (Ctx.load, Ctx.beta)
Ctx.load, Ctx.beta = (load, beta)
T = A.analyse("test")
X = Second(lambda k: store[k])
check(T, X, True)
K = A.Book(Ctx("test"))
k = 0
for name in ("M_difference_course", "S_difference_course"):
    for _, r in T[name][T[name].reading != "not interpreted"].iloc[::7].iterrows():
        a, b = (K.get(r.a), K.get(r.b))
        bf = a.boot[r.quantity] - b.boot[r.quantity]
        end = int(r.searched_to_step)
        v = {50: [], 90: []}
        big = []
        for i in range(A.NBOOT):
            if r.quantity == "lB":
                d = a.bl[i, : end + 1] - b.bl[i, : end + 1]
            else:
                f = lambda x: np.r_[0, x.bd[i], np.full(end - x.bd.shape[1], x.bd[i, -1])] / x.boot["TR"][i]
                d = f(a) - f(b)
            s = d / bf[i]
            big.append(s[: int(r.largest_share_searched_to_step) + 1])
            for p in v:
                h = np.flatnonzero(s >= p / 100)
                if len(h):
                    t = h[0]
                    v[p].append(t - 1 + (p / 100 - s[t - 1]) / (s[t] - s[t - 1]) if t else 0.0)
        for p in v:
            x = np.sort(v[p])
            if len(x) < 0.95 * A.NBOOT:
                assert not isfinite(r[f"first_step_{p}pct_low"])
                continue
            q = lambda c: float(np.interp(c * (len(x) - 1), np.arange(len(x)), x))
            assert (
                abs(q(0.025) - r[f"first_step_{p}pct_low"]) < 1e-06
                and abs(q(0.975) - r[f"first_step_{p}pct_high"]) < 1e-06
                and (abs(x.std(ddof=1) - r[f"first_step_{p}pct_se"]) < 1e-06)
            )
            k += 1
        big = np.array(big)
        assert (
            abs(big[:, int(r.largest_share_step)].std(ddof=1) - r.largest_share_se) < 1e-06
            and abs(big.argmax(1).std(ddof=1) - r.largest_share_step_se) < 1e-06
        )
assert k > 8
sr = T["series"]
sd = T["series_rule_differences"]
for key in ("M-base-160-XOR", "W-base-OR2XOR-s5", "N-rrg-OR"):
    d = store[key]
    n = d["traj"]
    R = len(d["T"])
    g = sr[sr.cell == key]
    for i, c in enumerate("CR"):
        S = n[:, i].sum(0) / R
        assert (
            np.allclose(g[f"repeat_arrivals_{c}"], S[3] - S[5])
            and np.allclose(g[f"repeat_adoptions_{c}"], S[4] - S[2])
            and np.allclose(g[f"sites_reached_{c}"], S[5])
            and np.allclose(g[f"contaminated_arrivals_{c}"], S[3])
        )
    gr = lambda m: np.r_[0, np.cumsum(np.log1p(m[1, 2] / m[1, 0]) - np.log1p(m[0, 2] / m[0, 0]))[:-1]]
    full = n.sum(0)
    w = slice(1, 60)
    J = np.array([gr((full - n[j])[..., :60]) for j in range(100)])
    e = (0.99 * ((J - J.mean(0)) ** 2).sum(0)) ** 0.5
    assert np.allclose(g.growth.values[w], gr(full[..., :60])[w]) and (abs(g.growth_se.values[w] / e[w] - 1) < 0.3).all()
g = lambda k: sr[sr.cell == k].growth_se.values[:60]
x = sd[(sd.setting == "base") & (sd.L == 160) & (sd.pair == "XOR-OR")]
assert np.allclose(x.growth_se.values[:60], np.hypot(g("M-base-160-XOR"), g("M-base-160-OR")))
print(
    "ok  synthetic cells: summaries, references, errors, allowances, position, settled step, common settling, series and course of the differences agree with a second calculation within the tolerances;",
    len(store),
    "cells",
    flush=True,
)
Ctx.load, Ctx.beta = keep
if (real_out / "smoke" / "raw").exists():
    os.environ["OUTPUT_DIR"] = str(real_out)
    group = {"M": "M", "W": "W", "K": "K", "S": "S", "G": "G", "N": "N"}
    mem = {}

    def raw(k):
        if k not in mem:
            h = re.sub("^grid-", "", k)[0] if not k.startswith("sens") else "G" if k.startswith("sens-G") else "M"
            with np.load(real_out / f"smoke/raw/{h}/{k}.npz") as z:
                mem[k] = {a: z[a] for a in ("T", "traj", "start")}
        return mem[k]

    try:
        T = A.analyse("smoke", tmp / "smoke-results")
    except ValueError as e:
        if "another simulator" not in str(e):
            raise
        T = None
        print("    smoke cells come from another simulator: skipped")
    if T is not None and (T["cells"].status == "complete").all():
        check(T, Second(raw), False)
        print("ok  smoke cells: the same agreement")
shutil.rmtree(tmp)
print("pass")

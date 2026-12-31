"""python timing_scope/tests/test_estimators.py   Cell definitions, matching, the store and the estimators, with few and small simulator calls."""

import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd

if not __debug__:
    sys.exit("run without python -O: the checks use assert")
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT)]
tmp = Path(tempfile.mkdtemp(prefix="estimators"))
os.environ["OUTPUT_DIR"] = str(tmp)
os.environ["OMP_NUM_THREADS"] = os.environ.get("TEST_THREADS", "4")
import analyze as A, drive as D
from common import Cell, Ctx, FitFailure, Missing, OR_BETA, GROUPS, STAGES, dump, matched_rate, rule


def say(*x):
    print("ok ", *x, flush=True)


def raises(E, f, *a, **k):
    try:
        f(*a, **k)
    except E as e:
        return str(e)
    raise AssertionError(f"{E.__name__} expected")


assert (
    abs(OR_BETA - 0.85 * 0.05004) < 1e-12
    and matched_rate("base", "OR", 160) == (0.04284254, 135.2081)
    and (matched_rate("slow", "FADE", 320) == (0.01875917, 351.3814))
)
seeds = []
real = D.or_life
rb = Ctx.beta
D.or_life = lambda ctx, L, k: (100.0, 0.1)
Ctx.beta = lambda self, key: 0.05
for st in STAGES:
    c = Ctx(st)
    if "sens" not in c.S:
        c.S = dict(STAGES["main"], seed=c.S["seed"])
    L = dict(
        M=D.m_cells(c), W=D.w_cells(c), K=D.matched_cells(c, D.k_fits(c)), S=D.s_fixed(c) + D.s_matched(c), G=D.g_cells(c), N=D.n_cells(c)
    )
    fits = D.k_fits(c) + D.s_fits(c) + D.n_fits(c)
    assert {g: len(x) for (g, x) in L.items()} == dict(M=72, W=42, K=6, S=45, G=48, N=12) and len(fits) == 42
    x = [y for g in L.values() for y in g]
    for f in fits:
        x += [D.fit_cell(c, f, "locate", j, 0.05) for j in range(9)] + [D.fit_cell(c, f, "grid", j, 0.05) for j in range(5)]
    assert len({y.key for y in x}) == len(x)
    seeds += [y.args["seed"] for y in x]
    if st == "main":
        assert {g: sum((y.args["runs"] for y in v if "sens" not in y.info)) for (g, v) in L.items()} == dict(
            M=24 * 400000, W=40 * 400000 + 2 * 40000, K=6 * 400000, S=45 * 200000, G=16 * 200000, N=12 * 200000
        )
        W = L["W"]
        assert {y.key for y in W if y.args["runs"] == 40000} == {"W-base-OR@XOR", "W-base-XOR2OR-s10@XOR"}
assert len(set(seeds)) == len(seeds) and min(seeds) > 4000000000
a = next((c for c in W if c.key == "W-slow-XOR2OR-s80")).args
assert (
    a["switch"] == 80
    and a["rule"] == rule("XOR", matched_rate("slow", "XOR", 160)[0], "slow")
    and (a["rule2"] == rule("OR", matched_rate("slow", "OR", 160)[0], "slow"))
    and (a["gamma"] == 0.2)
)
a = next((c for c in W if c.key == "W-base-OR2XOR-s10@XOR")).args
assert a["rule"].split(",")[-1] == a["rule2"].split(",")[-1] == "0.04993435"
D.or_life = real
Ctx.beta = rb
say("1 cell list, run numbers, matched rates;", len(seeds), "distinct seeds over all stages")
t = lambda b: 100 * (b / 0.05) ** 5
g = np.geomspace(0.045, 0.055, 5)
assert abs(D.interpolate(g, t(g), 110.0) / (0.05 * 1.1**0.2) - 1) < 1e-06
raises(FitFailure, D.interpolate, g, [90, 100, 99, 110, 120], 105.0)
raises(FitFailure, D.interpolate, g, t(g), 500.0)
ctx = Ctx("test")
fit = D.k_fits(ctx)[0]


def fake(life, capped=99):
    seen = []

    def get(c):
        seen.append(c.key)
        j = int(c.key.rsplit("-", 1)[1])
        T = np.full((200, 2), life(c.info["beta"] / fit["ref"]))
        if c.key.startswith("locate") and j >= capped:
            T[0, 1] = c.args["cap"] + 1
        return dict(T=T)

    get.seen = seen
    return get


life = lambda x: fit["tau"] * x**5
g = fake(life)
b, cells, _ = D.match(ctx, fit, g)
assert abs(b / fit["ref"] - 1) < 1e-05 and len(cells) == 5 and [k for k in g.seen if k.startswith("locate")][-1].endswith("-7")
assert abs(D.match(ctx, fit, fake(life, capped=7))[0] / fit["ref"] - 1) < 1e-05
for m, g in (
    ("not enclosed", fake(life, capped=5)),
    ("not enclosed", fake(lambda x: life(x) / 9)),
    ("not enclosed", fake(lambda x: life(x) * 9)),
    ("not increasing", fake(lambda x: life(x) * (1 if abs(x - 0.8125) > 0.01 else 0.5))),
):
    assert m in raises(FitFailure, D.match, ctx, fit, g)
fit2 = dict(fit, tau=128.0)
g = fake(lambda x: 128.0 if abs(x - 0.7) < 1e-05 else 128 * (x / 0.7) ** 5)
lo, hi = D.bracket(ctx, fit2, g)
assert abs(lo / fit["ref"] - 0.7) < 1e-06 and abs(hi / fit["ref"] - 0.75625) < 1e-06 and (len(g.seen) == 2)
assert abs(D.match(ctx, fit2, fake(lambda x: 128.0 if abs(x - 0.7) < 1e-05 else 128 * (x / 0.7) ** 5))[0] / fit["ref"] - 0.7) < 0.0001


class Kept(Ctx):
    load = staticmethod(fake(life))


k = Kept("test")
k.fits.mkdir(parents=True)
rec = D.fit_record(fit, *D.match(k, fit, k.load))
dump(rec, k.fit_file(fit["key"]))
D.check_fit(k, fit)
dump(dict(rec, beta=0.035), k.fit_file(fit["key"]))
assert "differs" in raises(ValueError, D.check_fit, k, fit) and "differs" in raises(
    ValueError, D.check_fit, k, dict(fit, tau=fit["tau"] * 1.001)
)
k.fit_file(fit["key"]).unlink()
assert "missing" in raises(ValueError, D.check_fit, k, fit)
seen = []
old_, D.or_life = ((D.or_life, D.check_fit), lambda c, L, k_: (100.0, 0.1))
D.check_fit = lambda c, f_: seen.append(f_["key"])
sim_, D.simulate = (D.simulate, lambda *x: 1 / 0)
for g_ in "GN":
    try:
        D.run_group(ctx, g_)
    except Exception:
        pass
D.or_life, D.check_fit = old_
D.simulate = sim_
assert seen[:6] == [f"S-{L}-{r}" for L in ("320-1024", "160-256") for r in ("XOR", "COIN", "FADE")], seen
say("2 matching: interpolation; points at the cap dropped; non-monotone and unenclosed targets stop with an error")
c = D.m_cells(ctx, False)[0]
raises(Missing, ctx.load, c)
d = ctx.run(c)
f, m = ctx.files(c)
s = f.stat().st_mtime_ns
ctx.run(c)
assert f.stat().st_mtime_ns == s and (not list(f.parent.glob("*.bin")))
o = Cell("M", c.key, dict(c.args, seed=1), **c.info)
raises(ValueError, ctx.load, o)
raw = f.read_bytes()
f.write_bytes(raw[:-1] + b"x")
raises(ValueError, ctx.load, c)
f.write_bytes(raw)
ctx.load(c)
m.unlink()
raises(Missing, ctx.load, c)
d2 = ctx.run(c)
assert (d["T"] == d2["T"]).all()
bad = Cell("M", "bad", dict(c.args, rule="9,0,0,0,0,.1"), **c.info)
assert "simulator exit 3" in raises(RuntimeError, ctx.run, bad) and (not ctx.files(bad)[1].exists())
low = Cell("M", "low", dict(c.args, cap=100), **c.info)
x = ctx.run(low)
assert (
    (x["T"] == d["T"]).all()
    and json.load(open(ctx.files(low)[1]))["cap_used"] == 400
    and ((tmp / "test" / "STATUS").read_text().count("cap reached") == 2)
    and (ctx.load(low)["T"] == x["T"]).all()
)
cen = Cell("M", "cen", dict(c.args, cap=100, arms=1, series=0), **c.info, censored=True)
assert (ctx.run(cen)["T"][:, 1] == np.minimum(d["T"][:, 1], 101)).all()
raises(ValueError, ctx.load, Cell("M", "cen", cen.args, **c.info))
raises(ValueError, D.run_group, ctx, "G")
say("3 store: finished cells skipped, interrupted cells repeated, altered or foreign cells refused, G refuses to start before S")


class Fake:
    """A store holding one synthetic cell."""

    def __init__(self, x):
        self.x = x

    def load(self, c):
        return self.x


def synthetic(B=0.13, lam=0.03, A_R=100.0, noise=0.0, nb=100, Rn=2000, tau=135.0, seed=0, m=900, same_a=0.14):
    t = np.arange(m)
    r = np.random.default_rng(seed)
    nR = A_R * np.exp(-lam * t)
    nC = B * nR * (1 + 3 * np.exp(-t / 4.0))
    k = 256
    nR[0] = nC[0] = k
    S = [1 - np.exp(-same_a * x) for x in (B * A_R * np.exp(-lam * t), A_R * np.exp(-lam * t))]
    per = Rn // nb
    tr = np.zeros((nb, 2, 6, m))
    T = np.zeros((Rn, 2), int)
    for a, (n, s) in enumerate(zip((nC, nR), S)):
        s = s.copy()
        s[0] = 1
        q = (np.arange(Rn) + 0.5) / Rn
        r.shuffle(q)
        T[:, a] = (s[None] > q[:, None]).sum(1)
        T[:, a] = np.minimum(T[:, a], m - 1)
        alive = T[:, a][:, None] > t
        b = np.arange(Rn) % nb
        tr[:, a, 1] = np.stack([alive[b == j].sum(0) for j in range(nb)])
        tr[:, a, 0] = per * n * np.exp(noise * r.normal(size=(nb, 1)))
        tr[:, a, 2] = np.r_[tr[0, a, 0, 1:] / 0.6 - tr[0, a, 0, :-1], 0]
        tr[:, a, 3] = 2 * tr[:, a, 2]
        tr[:, a, 4] = tr[:, a, 5] = tr[:, a, 2]
    return dict(traj=tr, T=T, start=np.zeros((nb, 2, 3)), head=None)


def est(**k):
    return A.Cell(Fake(synthetic(**k)), Cell("M", "synthetic" + str(k.get("seed", 0)), {}, tau=k.get("tau", 135.0), k=256))


x = est()
p = x.p
assert (
    abs(p["B"] - 0.13) < 1e-06
    and abs(p["lam"] - 0.03) < 1e-09
    and (abs(p["lamC"] - 0.03) < 0.0001)
    and (abs(p["shift"] - np.log(1 / 0.13) / 0.03) < 0.001)
    and (abs(p["flat"]) < 0.0001)
)
lr = np.log(1 / 0.13 / (1 + 3 * np.exp(-np.arange(200) / 4.0)))
want = np.flatnonzero(abs(lr - np.log(1 / 0.13)) > 0.05)[-1] + 1
assert p["t_amp"] == want, (p["t_amp"], want)
assert abs(p["early_term"] + p["shift_term"] - p["leftover"] - p["dT"]) < 1e-09
sr = x.S[1]
i = int(p["shift"])
t0 = 54
assert (
    abs(p["shift_term"] - (sr[t0 : t0 + i].sum() + (p["shift"] - i) * sr[t0 + i])) < 1e-09
    and abs(p["early_term"] - (x.S[1] - x.S[0])[:t0].sum()) < 1e-09
)
s = A.series(x)
assert (
    abs(s.shift_leftover[t0:]).max() < 0.003 and abs(p["leftover"]) < 0.2 and (abs(s.shift_leftover[t0:600].sum() - p["leftover"]) < 1e-06)
)
assert abs(p["log_rest"] - (np.log(p["dT"]) - np.log(p["shift"]))) < 1e-12 and p["dT"] < p["shift"]
y = est(lam=0.004, seed=2, m=6000)
p = y.p
assert y.near and "near critical" in y.flags() and np.isnan(y.se["shift_term"]) and np.isfinite(y.se["lB"]) and (y.cut < y.n.shape[-1])
b = window0 = 54
i = int(p["shift"])
sr = y.S[1]
assert (
    abs(p["shift_term"] - (sr[b : b + i].sum() + (p["shift"] - i) * sr[b + i])) < 1e-08
    and p["shift_term"] > 400
    and np.isfinite(p["t_life90"])
    and (abs(A.series(y).shift_leftover[b:].sum() - p["leftover"]) < 1e-06)
)
assert A.leftover_direct(np.array([1, 0.5, 0.2]), np.array([1, 0.8, 0.6]), 1.5, 0) == 1 - (0.8 + 0.6) / 2 + 0.5 - 0.3 + 0.2 and np.isnan(
    A.leftover_direct(np.ones(3), np.ones(3), np.nan, 0)
)
assert est(lam=0.01139, seed=2).near and (not est(lam=0.01565, seed=2).near)
z = synthetic(seed=4)
z["traj"][:, 0, 0, 100:] = 0
z = A.Cell(Fake(z), Cell("M", "ends", {}, tau=135.0, k=256))
assert (
    "no active C run at the end of the window" in z.flags()
    and "lambda_C" in z.flags()
    and ("no active R" not in z.flags())
    and ("no active" not in x.flags())
    and (len(y.flags().split("; ")) == y.flags().count(";") + 1)
    and (
        [v for v in y.flags().split("; ") if v.startswith("near")]
        == ["near critical (only ln(1/B) is compared, no standard errors for the shift terms)"]
    )
)
z = synthetic(seed=6)
z["traj"][:, 0, 0, 95] = z["traj"][:, 0, 0, 95] * 1.2
z = A.Cell(Fake(z), Cell("M", "late", {}, tau=135.0, k=256))
assert z.p["t_amp_window"] == 96 == z.boot["t_amp_window"].min() and x.p["t_amp_window"] == want and (z.end >= 108)
z = synthetic(seed=6)
z["traj"][:, 0, 0, 115] = z["traj"][:, 0, 0, 115] * 1.2
z = A.Cell(Fake(z), Cell("M", "later", {}, tau=135.0, k=256))
assert z.p["t_amp_window"] == want and z.p["t_amp"] == 116
m_ = [1.0] * 30 + [0.98] * 78 + [0.9, 0.98]
assert (
    A.settle(np.array(m_), 0.98, 107) == 0
    and np.isnan(A.settle(np.array(m_), 0.98, 108))
    and (A.settle(np.array(m_), 0.98, 109) == 109)
    and (A.settle(np.array([0.5] * 7 + m_), 0.98, 100) == 7)
)
D_ = np.array([0, 1, 2, 3, 4, 4.0])
assert (
    A.reach(D_, 4.0, 0.5, 5) == 2
    and abs(A.reach(D_, 4.0, 0.9, 5) - 3.6) < 1e-12
    and (A.reach(-D_, -4.0, 0.5, 5) == 2)
    and np.isnan(A.reach(D_, 8.0, 0.9, 5))
    and np.isnan(A.reach(D_, np.nan, 0.5, 5))
)
say("4 synthetic decay: B, lambda, the shift and the settling step are recovered; early + shift - leftover = dT exactly")
for j in (0, 1, 4, 17):
    c = D.m_cells(ctx, False)[j]
    ctx.run(c)
    x = A.Cell(ctx, c)
    s = A.series(x)
    ok = np.isfinite(s.ln_nR_over_nC)
    e = abs(s.growth + s.recovery - s.ln_nR_over_nC)[ok].max()
    assert ok.sum() > 50 and e < 1e-10, e
    tot = (x.S[1] - x.S[0]).sum()
    assert (
        abs(tot - (x.T[:, 1].mean() - x.T[:, 0].mean())) < 1e-10
        and abs(x.p["early_term"] + x.p["shift_term"] - x.p["leftover"] - x.p["dT"]) < 1e-09
    )
say("5 simulated cells: ln(n_R/n_C) = growth + recovery and dT = sum(S_R-S_C), to rounding")
r = np.random.default_rng(1)
X = [est(noise=0.05, seed=i) for i in range(40)]
sd = np.std([x.p["lB"] for x in X], ddof=1)
se = np.mean([x.se["lB"] for x in X])
assert abs(np.log(se / sd)) < 0.4 and abs(se - 0.05 * 2**0.5 / 10) < 0.0012, (se, sd)
T = x.T
x = est(seed=3)
y = x.p["y"]
C, R = (x.T[:, 0], x.T[:, 1])
dl = (1 - y) * (C.var() / C.mean() ** 2 / len(C) + R.var() / R.mean() ** 2 / len(R)) ** 0.5
assert abs(np.log(x.se["y"] / dl)) < 0.3
say("6 resampled standard errors agree with the spread over repeated samples and with the delta method")
assert [A.classify(*v) for v in ((0.1, 0.2), (-0.2, -0.1), (-0.1, 0.2), (np.nan, 1), (0, 1))] == [
    "same direction",
    "opposite direction",
    "not detected",
    "undefined",
    "not detected",
]
from scipy.stats import norm

assert (
    A.FAMILY == dict(M=18, W=48, S=27, G=12, N=8, K=6)
    and abs(A.zcrit("S") - norm.isf(0.025 / 27)) < 1e-09
    and (abs(A.slope([0, 1, 2, 3], [0, 1, 3, 3.5], 1.5) - 2) < 1e-12)
)
e = dict(x=1)
z = est(B=1.2, seed=5)
assert not z.p["lB"] > 0 and np.isnan(z.p["llB"]) and ("B>=1" in z.flags()) and np.isfinite(z.p["dT"])
say("7 classes are exclusive; B>=1 is flagged and the raw differences remain")
shutil.rmtree(tmp / "test")
T = A.analyse("test")
for n in (
    "M_contrasts",
    "M_log_terms",
    "M_prediction_common",
    "M_prediction_contrast",
    "W_differences",
    "W_position",
    "W_settled_step",
    "W_rule_and_rate",
    "K_contrasts",
    "S_contrasts",
    "S_one_rate",
    "S_size",
    "G_contrasts",
    "G_six_points",
    "G_steps",
    "N_contrasts",
    "N_types",
    "N_beside_G",
    "cells",
    "counts",
):
    d = T[n]
    assert len(d) and (d.status == "incomplete").all() and (not {"classification", "estimate", "y"} & set(d.columns)), n
c = T["counts"]
assert dict(zip(c.summary + c.quantity, c.comparisons)) == {
    "M_contrastslny": 18,
    "M_contrastslB": 18,
    "W_differencesy": 48,
    "W_differenceslB": 48,
    "S_contrastsy": 27,
    "S_contrastslB": 27,
    "G_contrastsy": 12,
    "G_contrastslB": 12,
    "N_contrastsy": 8,
    "N_contrastslB": 8,
    "K_contrastslny": 6,
    "K_contrastslB": 6,
}, c
ctx = Ctx("test")
for x in D.m_cells(ctx):
    if x.key in ("M-base-160-OR", "M-base-160-XOR") or x.info.get("sens") in ("M-base-160-OR", "M-base-160-XOR"):
        ctx.run(x)
d = A.analyse("test")["M_contrasts"]
ok = d[d.status == "complete"]
assert set(ok.pair) == {"XOR-OR"} and len(ok) == 6 and d[d.status != "complete"].classification.isna().all()
v = ok[(ok.quantity == "lB") & (ok.role == "primary")].iloc[0]
assert abs(v.high - v.low - 2 * (v.z * v.se + v.allowance)) < 1e-09 and v.allowance > 0
say('8 missing cells: every summary says "incomplete", without estimates or classes; the family sizes are as defined')
shutil.rmtree(tmp)
print("pass")

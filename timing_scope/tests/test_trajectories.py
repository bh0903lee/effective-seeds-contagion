"""python timing_scope/tests/test_trajectories.py   Tests of the trajectory mode, the starts and the graphs (TEST_THREADS, default 4)."""

import hashlib, io, json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd

if not __debug__:
    sys.exit("run without python -O: the checks use assert")
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import graphs as G, reference as REF
from common import read_bin, fade_f, RULES, rule

TH = int(os.environ.get("TEST_THREADS", "4"))
assert TH >= 1
tmp = Path(tempfile.mkdtemp(prefix="trajectories"))
SIM = str(ROOT.parent / "simulator" / "simulator")
n_out = [0]


def call(*a, exe=SIM, threads=TH, ok=True):
    p = subprocess.run([exe, *map(str, a)], capture_output=True, env=dict(os.environ, OMP_NUM_THREADS=str(threads)))
    assert (p.returncode == 0) == ok, (a, p.returncode, p.stderr)
    return p.stdout


def raw(threads=TH, **a):
    n_out[0] += 1
    f = tmp / f"{n_out[0]}.bin"
    call("trajectory", *(f"{k}={v}" for (k, v) in a.items()), f"out={f}", threads=threads)
    b = f.read_bytes()
    d = read_bin(f)
    f.unlink()
    return (b, d)


same = lambda x, y: x[0] == y[0]


def say(*x):
    print("ok ", *x, flush=True)


R = {r: lambda b, r=r: rule(r, b, "base") for r in RULES}
R["LOSS"] = lambda b: f"0,0.06,0,0,0,{b}"
for ell, gam, b in ((6, 0.4, 0.045), (12, 0.4, 0.0135), (6, 0.2, 0.017)):
    for r in ("OR", "XOR", "COIN", "FADE", "LOSS"):
        for H in (100000, 25):
            o = pd.read_csv(
                io.BytesIO(
                    call("extinction", "L=64", "k=40", "runs=200", f"steps={H}", "seed=11", f"ell={ell}", f"gamma={gam}", "rule=" + R[r](b))
                )
            )
            d = raw(L=64, k=40, runs=200, seed=11, ell=ell, gamma=gam, cap=H, rule=R[r](b))[1]
            assert (o["T"].values.reshape(-1, 2) == d["T"]).all(), (r, H)
say("2 trajectory mode reproduces the extinction times of the extinction mode, run by run (also with a cap)")
rng = lambda s: np.random.Generator(np.random.PCG64(s))
Ls = 24
kinds = dict(
    torus=G.torus(Ls),
    rew0=G.rewire(Ls, 0, rng(1)),
    rew1=G.rewire(Ls, 0.01, rng(2)),
    rew10=G.rewire(Ls, 0.1, rng(3)),
    rrg=G.regular(Ls * Ls, rng(4)),
)
path = {}
for k, x in kinds.items():
    G.check(x)
    path[k] = tmp / f"g-{k}.bin"
    G.save(path[k], [x])
    assert (G.load(path[k])[0] == x).all()
assert G.check(kinds["torus"])["triangles"] == 4 * Ls * Ls and (kinds["rew0"] == kinds["torus"]).all()
for k, p in (("rew1", 0.01), ("rew10", 0.1)):
    assert G.overlap(kinds[k], Ls) == 2 * round(p * 4 * Ls * Ls / 2) / (4 * Ls * Ls)
A, B, C_ = (G.regular(Ls * Ls, rng(7)), G.regular(Ls * Ls, rng(7)), G.regular(Ls * Ls, rng(8)))
assert (A == B).all() and (A != C_).any()


def broken(f):
    x = kinds["rrg"].copy()
    f(x)
    try:
        G.check(x)
    except ValueError:
        pass
    else:
        raise AssertionError("a broken graph passed")
    g = tmp / "broken.bin"
    G.save(g, [x])
    call("trajectory", f"L={Ls}", "k=5", "runs=100", "rule=" + R["OR"](0.1), f"graph={g}", f"out={tmp}/x", ok=False)


def loop(x):
    x[3, 0] = 3


def multi(x):
    x[3, 0] = x[3, 1]


def oneway(x):
    x[3, 0] = next((w for w in range(Ls * Ls) if w not in x[3] and w != 3))


for f in (loop, multi, oneway):
    broken(f)
two = np.concatenate([G.torus(8), G.torus(8) + 64])
try:
    G.check(two)
    raise AssertionError("disconnected graph passed")
except ValueError:
    pass
for k in G.TYPES:
    f = ROOT / "graphs" / f"{k}.json"
    if f.exists():
        m = json.load(open(f))
        X = G.load(f.with_suffix(".bin"))
        assert hashlib.sha256(f.with_suffix(".bin").read_bytes()).hexdigest() == m["sha256"] and len(X) == (1 if k == "torus" else 20)
        for x, d in zip(X, m["graphs"]):
            c = G.check(x)
            assert c["triangles"] == d["triangles"]
        assert len({x.tobytes() for x in X}) == len(X)
        if k in G.SHARE:
            assert all((abs(d["changed"] - G.SHARE[k]) < 0.0001 for d in m["graphs"]))
        if k == "rrg":
            t = np.array([d["triangles"] for d in m["graphs"]])
            assert abs(t.mean() - 343 / 6) < 5 * (343 / 6 / len(t)) ** 0.5, t.mean()
    else:
        print("    graphs/ not built yet:", k)
say("3 graphs: degree 8, simple, symmetric, connected, exact changed share, reproducible; files with a loop, a multiple edge or a one-way edge are refused by both checks, a disconnected graph by graphs.check")
cnt = 0
for g in ("torus", "rew0", "rew1", "rew10", "rrg"):
    for r in ("OR", "XOR", "COIN", "COINP", "FADE", "LOSS"):
        for ell, b in ((6, 0.06), (12, 0.02)):
            for k, M in ((1, 1), (5, 1), (50, 1), (50, 50)):
                a = dict(L=Ls, k=k, M=M, runs=100, batches=10, seed=21 + k, ell=ell, cap=60, rule=R[r](b), fixed=1)
                on = {} if g == "torus" else dict(graph=path[g])
                x = raw(**a, **on)
                y = raw(**a, **on, origins="full")
                assert same(x, y), (g, r, ell, k)
                cnt += 1
                if g == "torus":
                    assert same(x, raw(**a, origins="rect"))
                if g == "rew0":
                    z = raw(**a)
                    assert (z[1]["T"] == x[1]["T"]).all() and (z[1]["traj"] == x[1]["traj"]).all()
a = dict(L=64, k=5, runs=100, batches=10, seed=5, cap=60, rule=R["OR"](0.06), fixed=1)
for kind, x in (("rew10", G.rewire(64, 0.1, rng(5))), ("rrg", G.regular(4096, rng(6)))):
    f = tmp / f"big-{kind}.bin"
    G.save(f, [x])
    assert same(raw(**a, graph=f), raw(**a, graph=f, origins="full"))
f = tmp / "t160.bin"
G.save(f, [G.torus(160)])
for r, b in (("OR", 0.0428), ("XOR", 0.0499)):
    a = dict(L=160, k=50, runs=100, seed=5, rule=R[r](b), fixed=1)
    x = raw(**a)
    assert same(x, raw(**a, origins="full"))
    assert (raw(**a, graph=f)[1]["traj"] == x[1]["traj"]).all()
say(f"4 origins found by search = every site as origin, exactly, {cnt} cells with 1, 5 and 50 active sites; 0% rewiring = torus")
x, y = (
    raw(L=64, k=40, runs=20000, seed=s, rule=R["OR"](0.0428), **g)[1]["T"]
    for (s, g) in ((31, {}), (32, dict(graph=(G.save(tmp / "t64.bin", [G.torus(64)]), tmp / "t64.bin")[1])))
)
z = (x.mean(0) - y.mean(0)) / np.sqrt((x.var(0) + y.var(0)) / 20000)
assert abs(z).max() < 4
say("4b search and square: mean extinction times agree within sampling error with ordinary draws, |z|", np.round(abs(z), 2))


def first_step(nb, ell, rule_):
    """Expected contaminated arrivals at inactive sites when only site 0 is active (OR, FADE, COIN or COIN-permanent)."""
    q, c, f, h, perm, _ = map(float, rule_.split(","))
    n = len(nb)
    w = lambda j: 1.0 if j == 1 else (1 - f) ** (j - 1) if f else h if h else 1.0
    P = np.zeros((ell + 1, n))
    P[0] = 1
    tot = 0.0
    for _ in range(ell):
        D = P.copy()
        D[1:, 0] = P[:-1, 0]
        D[0, 0] = 0
        P = np.stack([x[nb].sum(1) / 8 for x in D])
        tot += sum((w(j) * P[j, 1:].sum() for j in range(1, ell + 1)))
    return tot


zs = []
for name, x in (("torus", G.torus(64)), ("rew10", G.rewire(64, 0.1, rng(5))), ("rrg", G.regular(4096, rng(6)))):
    f = tmp / f"one-{name}.bin"
    G.save(f, [x])
    for r in ("OR", "FADE", "COINP"):
        for ell in (2, 4):
            e = []
            for v in range(0, 4096, 64 if name != "torus" else 4096):
                p = np.arange(4096)
                p[[0, v]] = [v, 0]
                e.append(first_step(p[x[p]], ell, R[r](0)))
            N = 40000
            d = raw(
                L=64,
                k=1,
                runs=N,
                batches=100,
                cap=1,
                series=1,
                seed=50 + ell,
                ell=ell,
                rule=R[r](0),
                **{} if name == "torus" else dict(graph=f),
            )
            A = d[1]["traj"][:, :, 3, 0] / (N / 100)
            zs.append((A.mean(0) - np.mean(e)) / np.hypot(A.std(0, ddof=1) / 10, np.std(e) / len(e) ** 0.5))
            assert abs(zs[-1]).max() < 4.5 and A.std(0).max() / 10 < 0.02 * np.mean(e), (name, r, ell, zs[-1])
say("4c first step from one active site with ordinary draws: mean arrivals agree with the exact path sums within sampling error, max |z|", np.abs(zs).max().round(2))
X = [G.regular(Ls * Ls, rng(60 + i)) for i in range(4)]
f = tmp / "four.bin"
G.save(f, X)
a = dict(L=Ls, k=20, runs=400, batches=20, seed=6, rule=R["OR"](0.03), cap=200)
m = np.arange(400) % 20 % 4
w = raw(**a, graph=f)[1]
for j, x in enumerate(X):
    g = tmp / f"only{j}.bin"
    G.save(g, [x])
    y = raw(**a, graph=g)[1]
    assert (y["T"][m == j] == w["T"][m == j]).all() and (y["T"][m != j] != w["T"][m != j]).any()
say("4d graphs in one file are assigned by batch")
base = dict(L=64, k=40, runs=200, seed=41, ell=6, gamma=0.4)
for a_, b_ in (("OR", "XOR"), ("XOR", "OR"), ("FADE", "OR"), ("COIN", "COINP")):
    ra, rb = (R[a_](0.045), R[b_](0.05))
    A, B = (raw(**base, rule=ra), raw(**base, rule=rb))
    assert same(raw(**base, rule=ra, switch=0, rule2=rb), B) and same(raw(**base, rule=ra, switch=10**6, rule2=rb), A)
    for s in (0, 1, 7):
        assert same(raw(**base, rule=ra, switch=s, rule2=ra), A)
    m = raw(**base, rule=ra, switch=5, rule2=rb)
    assert not same(m, A) and (not same(m, B))
    T = m[1]["traj"]
    assert (
        (T[:, :, :2, :6] == A[1]["traj"][:, :, :2, :6]).all()
        and (T[:, :, 2:, :5] == A[1]["traj"][:, :, 2:, :5]).all()
        and (T[:, :, 2, 5] != A[1]["traj"][:, :, 2, 5]).any()
    )
say("5 switch: equal rules, s=0 and late s are byte-identical to one rule; steps 0..s-1 use the first rule")


def against(nbs, graph, k, M, rules, switch, ell, gam, runs=20, batches=4, seed=77):
    L = int(len(nbs[0]) ** 0.5)
    par = [[float(v) for v in x.split(",")] for x in rules]
    T, S = REF.cell(nbs, k, M, runs, batches, seed, ell, gam, par, switch, cap=80)
    d = raw(
        L=L,
        k=k,
        M=M,
        runs=runs,
        batches=batches,
        seed=seed,
        ell=ell,
        gamma=gam,
        rule=rules[0],
        switch=switch,
        rule2=rules[1],
        fixed=1,
        cap=80,
        **{"graph": graph} if graph else {},
    )[1]
    assert (d["T"] == np.array(T)).all()
    X = np.zeros_like(d["traj"])
    for b in range(batches):
        for a in (0, 1):
            for t, v in S[b][a].items():
                X[b, a, :, t] = v
    W = X == d["traj"]
    assert W.all(), np.argwhere(~W)[:5]


small = [G.regular(100, rng(9)), G.rewire(10, 0.1, rng(10))]
gf = tmp / "small.bin"
G.save(gf, small)
names = ("OR", "XOR", "COIN", "COINP", "FADE", "LOSS")
cnt = 0
for i, a_ in enumerate(names):
    for j, b_ in enumerate(names):
        rl = (R[a_](0.08), R[b_](0.05))
        t = REF.torus(10)
        against([t], None, 8, (1, 4, 8, 2)[(i + j) % 4], rl, 3, 6, 0.4, seed=100 * i + j)
        against([x.tolist() for x in small], gf, 8, (1, 2)[j % 2], rl, 2, (6, 9)[i % 2], 0.3, seed=5000 + 100 * i + j)
        cnt += 2
say(
    f"6 Python reference, exact equality of every extinction time and sum: {cnt} cells, all 36 ordered rule pairs, torus and two graphs in one file, several clusters"
)
for a in (
    dict(L=160, k=256, runs=400, seed=3, rule=R["XOR"](0.0499)),
    dict(L=64, k=64, M=16, runs=400, seed=4, rule=R["COINP"](0.05), switch=5, rule2=R["OR"](0.04)),
    dict(L=Ls, k=20, runs=400, seed=4, rule=R["FADE"](0.05), graph=path["rrg"]),
):
    x = raw(threads=1, **a)
    assert same(x, raw(threads=TH, **a)) and same(x, raw(threads=max(2, TH // 3), **a))
say(f"7 output independent of the number of threads (1, {max(2, TH // 3)}, {TH})")
worst = 0
for gam, k in ((0.4, 40), (0.2, 7)):
    N = 200000
    d = raw(L=32, k=k, runs=N, seed=61, gamma=gam, rule=R["OR"](0))[1]["traj"].sum(0)
    t = np.arange(d.shape[-1])
    p = (1 - gam) ** t
    S = 1 - (1 - p) ** k
    assert (d[:, 2] == 0).all() and (d[:, 4] == 0).all()
    m = (S * N > 50) & ((1 - S) * N > 50)
    z = (d[:, 1] / N - S)[:, m] / np.sqrt(S * (1 - S) / N)[m]
    m2 = p * k * N > 50
    z2 = (d[:, 0] / N - k * p)[:, m2][:, 1:] / np.sqrt(k * p * (1 - p) / N)[m2][1:]
    worst = max(worst, abs(z).max(), abs(z2).max())
assert worst < 4.5
say("8 beta=0: S(t)=1-[1-(1-gamma)^t]^k and n(t)=k(1-gamma)^t, max |z|", round(worst, 2))


def weights(r, M, ell=6):
    d = pd.read_csv(
        io.BytesIO(call("weights", "L=160", "k=1024", f"M={M}", "runs=100", "seed=71", f"ell={ell}", "rule=" + R[r](0.05)))
    ).set_index("j")
    return (d.packets, d.contaminated / d.packets)


j = np.arange(1, 7)
f = fade_f("base")
want = dict(OR=np.ones(6), XOR=j % 2 * 1.0, COIN=np.r_[1, [0.5] * 5], COINP=np.r_[1, [0.5] * 5], FADE=(1 - f) ** (j - 1.0))
joint = dict(COIN=0.25, COINP=0.5, OR=1.0, XOR=0.0, FADE=(1 - f) ** 2)
for r in want:
    for M in (1, 64):
        N, w = weights(r, M)
        z = (w[j] - want[r]) / np.sqrt(np.maximum(want[r] * (1 - want[r]), 1e-12) / N[j])
        assert abs(z).max() < 4.5, (r, M, z)
        v = joint[r]
        assert abs(w[-1] - v) <= 4.5 * (v * (1 - v) / N[-1]) ** 0.5 + 1e-12, (r, w[-1])
say("9 contamination after the j-th active departure: COIN-permanent = COIN = 1,.5,.5,...; both 2nd and 3rd: .5 (permanent) and .25 (COIN)")
N = 20000
d = raw(L=32, k=64, M=64, runs=N, seed=81, rule=R["OR"](0.045))[1]
s = d["start"].sum(0)
e = 64 * 8 * 63 / 1023
assert (abs(s[:, 1] / N - e) < 5 * (2 * e / N) ** 0.5).all()
T = d["T"]
z = (T[:, 0].mean() - T[:, 1].mean()) / (T.var(0).sum() / N) ** 0.5
assert abs(z) < 4
last = 1000000000.0
for M in (1, 4, 16, 64):
    s = raw(L=64, k=64, M=M, runs=2000, seed=82, rule=R["OR"](0.045))[1]["start"].sum(0)[0] / 2000
    assert s[2] <= M and s[1] < last and (M > 1 or s[2] == 1)
    last = s[1]
call("trajectory", "L=64", "k=64", "M=5", "runs=100", "rule=" + R["OR"](0.1), f"out={tmp}/x", ok=False)
say("10 starts: M=k is the random start (inner edges and extinction time), one cluster is connected, inner edges fall with M")
d = raw(L=160, k=256, runs=1000, seed=91, rule=R["XOR"](0.0499))[1]
A, T = (d["traj"], d["T"])
b = np.arange(1000) % 100
assert (A[:, :, 1].sum(-1) == np.stack([np.bincount(b, T[:, x], 100) for x in (0, 1)], 1)).all() and A.shape[-1] == T.max() + 1
assert (
    (A[:, :, 0, 1:] <= A[:, :, 0, :-1] + A[:, :, 2, :-1]).all()
    and (A[:, :, 2] <= A[:, :, 4]).all()
    and (A[:, :, 4] <= A[:, :, 3]).all()
    and (A[:, :, 2] <= A[:, :, 5]).all()
    and (A[:, :, 5] <= A[:, :, 3]).all()
    and (A[:, :, 5] < A[:, :, 3]).any()
    and (A[:, :, 0] >= A[:, :, 1]).all()
)
n, u = (A[:, :, 0].sum((0, 1)), A[:, :, 2].sum((0, 1)))
m = n + u
keep = n[1:].sum() / m[:-1].sum()
assert abs(keep - 0.6) < 5 * (0.24 / m.sum()) ** 0.5
for j, k in ((1, "inner"), (2, "parts")):
    assert (d["start"][:, :, j] == np.stack([np.bincount(b, d[k][:, x], 100) for x in (0, 1)], 1)).all()
assert (d["parts"][:, 0] == 1).all() and d["parts"][:, 1].min() > 100 and (d["inner"][:, 0].min() > d["inner"][:, 1].max())


def shape(on, nb):
    on = set(on)
    inner = sum((w in on for v in on for w in nb[v]))
    left = set(on)
    parts = 0
    while left:
        st = [left.pop()]
        parts += 1
        while st:
            for w in nb[st.pop()]:
                if w in left:
                    left.remove(w)
                    st.append(w)
    return (inner, parts)


t = REF.torus(16)
d = raw(L=16, k=24, M=4, runs=100, seed=92, cap=1, rule=R["OR"](0.05))[1]
for i in range(100):
    for x in (0, 1):
        s = REF.Stream(92, 2 * i + x)
        on = REF.random_sites(256, 24, s) if x else REF.clusters(t, 24, 4, s)
        assert shape(on, t) == (d["inner"][i, x], d["parts"][i, x])
say("11 survivors sum to the extinction times exactly; n(t+1)=(1-gamma)[n(t)+u(t)] on average; start shapes per run equal the reference")
for bad in (
    ["trajectory", "L=64"],
    ["trajectory", "L=64", "k=5", "runs=10", "rule=0,0,0,0,0,.1", f"out={tmp}/x"],
    ["trajectory", "oops=1"],
    ["trajectory", "L=64", "k=5", "runs=100", "rule=1,0,0,.5,0,.1", f"out={tmp}/x"],
    ["trajectory", "L=64", "k=5", "runs=100", "rule=0,0,0,0,1,.1", f"out={tmp}/x"],
    ["trajectory", "L=64", "k=5", "runs=100", "switch=3", "rule=0,0,0,0,0,.1", f"out={tmp}/x"],
    ["weights", "L=24", "k=5", "runs=10", "rule=0,0,0,0,0,.1", f"graph={path['rrg']}"],
    ["trajectory", f"L={Ls}", "k=5", "runs=100", "rule=0,0,0,0,0,.1", f"graph={path['rrg']}", "origins=rect", f"out={tmp}/x"],
):
    call(*bad, ok=False)
say("12 malformed calls are refused, also in mode weights and origins=rect with a graph")
import shutil

shutil.rmtree(tmp)
print("pass")

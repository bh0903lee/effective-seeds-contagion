"""python timing_scope/tests/test_cells.py   The arguments of every cell of the main stage against a second, independent list, with made-up fitted rates and targets. Nothing is simulated."""

import json, os, sys, tempfile
from pathlib import Path
import pandas as pd

if not __debug__:
    sys.exit("run without python -O: the checks use assert")
P = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P))
os.environ["OUTPUT_DIR"] = tempfile.gettempdir() + "/no-output"
import drive as D
from common import Ctx

B = {}
for s in ("base", "long", "slow"):
    d = pd.read_csv(P.parent / "config" / "matched_rates.csv")
    for _, r in d[d.setting == s].iterrows():
        B[s, r.L, r["rule"]] = (r.beta, r.target)
F = {s: float(d[(d.setting == s) & (d["rule"] == "FADE")].parameter.iloc[0]) for s in ("base", "long", "slow")}
WALK = dict(base=(6, 0.4), long=(12, 0.4), slow=(6, 0.2))


def rs(r, b, s):
    return tuple(
        {"OR": (0, 0, 0, 0, 0), "XOR": (1, 0, 0, 0, 0), "COIN": (0, 0, 0, 0.5, 0), "COINP": (0, 0, 0, 0.5, 1), "FADE": (0, 0, F[s], 0, 0)}[
            r
        ]
    ) + (
        round(b, 8),
    )


g = lambda x: tuple((float(v) for v in x.split(",")))
fb = lambda k: round(0.03 + sum(map(ord, k)) % 997 * 1e-05, 8)
D.or_life = lambda c, L, k: (100.0 + L + k, 0.1)
Ctx.beta = lambda self, key: fb(key)
c = Ctx("main")
seen = {}


def chk(x, L, k, M, s, r1, runs, tau, sw=None, r2=None, graph=None):
    a = x.args
    assert (a["L"], a["k"], a["M"], a["ell"], a["gamma"], a["arms"], a["series"], a["cap"], a["batches"]) == (
        L,
        k,
        M,
        *WALK[s],
        2,
        1,
        131072,
        100,
    ), x.key
    assert (
        g(a["rule"]) == r1
        and a["runs"] == runs
        and (a.get("switch") == sw)
        and ((g(a["rule2"]) if "rule2" in a else None) == r2)
        and ((a["graph"][0] if "graph" in a else None) == graph)
        and (x.info["tau"] == tau)
    ), (x.key, a, x.info)
    seen.setdefault(x.group, set()).add(x.key)


for x in D.m_cells(c):
    p = x.key.split("-")
    s, L, r = (p[1], int(p[2]), p[3])
    b, t = B[s, L, r]
    if p[0] == "sens":
        chk(x, L, L * L // 100, 1, s, rs(r, b * (0.97, 1.03)[int(p[4])], s), 40000, t)
        assert x.info["sens"] == f"M-{s}-{L}-{r}"
    else:
        chk(x, L, L * L // 100, 1, s, rs(r, b, s), 400000, t)
want = {f"M-{s}-{L}-{r}" for s in WALK for L in (160, 320) for r in ("OR", "XOR", "COIN", "FADE")}
assert seen["M"] == want | {f"sens{k[1:]}-{j}" for k in want for j in (0, 1)}
for x in D.w_cells(c):
    k = x.key[2:]
    rate = None
    if "@" in k:
        k, rate = k.split("@")
    p = k.split("-")
    s = p[0]
    b = lambda r: B[s, 160, rate or r][0]
    t = B[s, 160, "OR"][1]
    if len(p) == 3:
        a_, b_ = p[1].split("2")
        chk(x, 160, 256, 1, s, rs(a_, b(a_), s), 40000 if b_ == "OR" and rate == "XOR" else 400000, t, int(p[2][1:]), rs(b_, b(b_), s))
        assert (x.info["a"], x.info["b"], x.info["step"]) == (a_, b_, int(p[2][1:]))
    else:
        chk(x, 160, 256, 1, s, rs(p[1], b(p[1]), s), 40000 if p[1] == "OR" and rate == "XOR" else 400000, t)
steps = dict(base=(1, 5, 10, 20, 40, 80), slow=(1, 10, 20, 40, 80, 160))
assert seen["W"] == {f"W-{s}-{p}-s{n}" for s in steps for p in ("OR2XOR", "XOR2OR") for n in steps[s]} | {
    f"W-{s}-{p}-s{n}" for s in steps for p in ("OR2FADE", "FADE2OR") for n in (5, 10, 20)
} | {"W-base-OR@XOR", "W-base-XOR@OR"} | {f"W-base-{p}-s10@{o}" for p in ("OR2XOR", "XOR2OR") for o in ("OR", "XOR")}
for x in D.matched_cells(c, D.k_fits(c)):
    p = x.key.split("-")
    L = int(p[2])
    chk(x, L, L * L // 100, 1, p[1], rs("COINP", fb(x.key), p[1]), 400000, B[p[1], L, "COIN"][1])
for x in D.s_fixed(c) + D.s_matched(c):
    _, L, k, r = x.key.split("-")
    x.info.setdefault("tau", 100.0 + int(L) + int(k))
    chk(
        x,
        int(L),
        int(k),
        1,
        "base",
        rs(r.replace("fix", ""), 0.042534 if r == "OR" else B["base", 160, "XOR"][0] if r == "XORfix" else fb(x.key), "base"),
        200000,
        100.0 + int(L) + int(k),
    )
assert (
    seen["S"] == {f"S-{L}-{k}-{r}" for L in (160, 320, 640) for k in (64, 256, 1024) for r in ("OR", "XORfix", "XOR", "COIN", "FADE")}
    and len(seen["K"]) == 6
)
for x in D.g_cells(c):
    p = x.key.split("-")
    sens = p[0] == "sens"
    p = p[sens:]
    M, r = (int(p[1]), p[2])
    b = 0.042534 if r == "OR" else fb(f"S-320-1024-{r}")
    chk(x, 320, 1024, M, "base", rs(r, b * ((0.97, 1.03)[int(p[3])] if sens else 1), "base"), 20000 if sens else 200000, 1444.0)
    if sens:
        assert x.info["sens"] == f"G-{M}-{r}"
want = {f"G-{M}-{r}" for M in (4, 16, 64, 256) for r in ("OR", "XOR", "COIN", "FADE")}
assert seen["G"] == want | {f"sens-{k}-{j}" for k in want for j in (0, 1)}
for x in D.n_cells(c):
    _, t, r = x.key.split("-")
    chk(
        x,
        160,
        256,
        1,
        "base",
        rs(r, (0.042534 if r == "OR" else fb(f"S-160-256-{r}")) if t == "torus" else fb(x.key), "base"),
        200000,
        516.0,
        graph=None if t == "torus" else t,
    )
assert seen["N"] == {f"N-{t}-{r}" for t in ("torus", "rew1", "rew10", "rrg") for r in ("OR", "XOR", "FADE")}
fits = D.k_fits(c) + D.s_fits(c) + D.n_fits(c)
assert {f["key"] for f in fits} == seen["K"] | {k for k in seen["S"] if not k.endswith(("OR", "fix")) or k.endswith("-XOR")} | {
    k for k in seen["N"] if "torus" not in k
}
for f in fits:
    p = f["key"].split("-")
    r = p[-1]
    b0 = {
        "K": lambda: B[p[1], f["L"], "COIN"][0],
        "S": lambda: B["base", 160 if f["L"] == 160 else 320, r][0],
        "N": lambda: 0.042534 if r == "OR" else B["base", 160, r][0],
    }[p[0]]()
    assert f["ref"] == b0 and f["rule"] == r
    assert f["tau"] == (B[p[1], f["L"], "COIN"][1] if p[0] == "K" else 100.0 + f["L"] + f["k"]) and f.get("graph") == (
        p[1] if p[0] == "N" else None
    )
    for kind, m, arms in (("locate", 9, 1), ("grid", 5, 2)):
        for j in range(m):
            x = D.fit_cell(c, f, kind, j, 0.04)
            a = x.args
            assert (
                (a["L"], a["k"], a["M"], a["arms"], a["runs"], a["ell"], a["gamma"], a["cap"])
                == (
                    f["L"],
                    f["k"],
                    1,
                    arms,
                    2000 if arms == 1 else 40000,
                    *WALK[f["setting"]],
                    round(20 * f["tau"]) if arms == 1 else 131072,
                )
                and g(a["rule"]) == rs(r, 0.04, f["setting"])
                and ((a["graph"][0] if "graph" in a else None) == f.get("graph"))
                and (bool(x.info["censored"]) == (arms == 1))
            ), f["key"]
import numpy as np

f = fits[0]
b, cells, tau = D.match(c, f, lambda x: dict(T=np.stack([np.full(50, 7.0), np.full(50, f["tau"] * (x.info["beta"] / f["ref"]) ** 5)], 1)))
assert abs(b / f["ref"] - 1) < 1e-05
print("ok  main-stage arguments equal a second list:", {k: len(v) for (k, v) in seen.items()}, "and", len(fits), "matches")
print("pass")

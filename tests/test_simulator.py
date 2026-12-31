"""python tests/test_simulator.py   The simulator against exact calculations. OMP_NUM_THREADS sets the number of threads."""
import io
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
from common import SIMULATOR, need, rule_text, weights

RULES = {"OR": (0, 0, 0, 0), "XOR": (1, 0, 0, 0), "COIN": (0, 0, 0, 0.5), "FADE": (0, 0, 0.8143, 0), "LOSS": (0, 0.06, 0, 0)}


def run(mode, rule, threads=None, **keys):
    q, c, f, h, beta = rule
    call = [str(SIMULATOR), mode, f"rule={q},{c},{f},{h},0,{beta}"] + [f"{k}={v}" for k, v in keys.items()]
    env = dict(os.environ, **({"OMP_NUM_THREADS": str(threads)} if threads else {}))
    return subprocess.run(call, capture_output=True, check=True, env=env).stdout


def output(*a, **k):
    return pd.read_csv(io.BytesIO(run(*a, **k)))


def exact(L, on, rule, ell, gamma):
    """P(site active after one step), by following the packet state (clean, contaminated, cleaned for good, clean after COIN) over all walks."""
    q, c, f, h, beta = rule
    n = L * L
    P = np.zeros((n, n))
    for v in range(n):
        for x in (-1, 0, 1):
            for y in (-1, 0, 1):
                if x or y:
                    P[v, (v // L + x) % L * L + (v % L + y) % L] += 1 / 8
    a = on.astype(bool)
    out = np.zeros(n)
    for target in range(n):
        clean, dirty, dead, seen = np.eye(n), np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
        for _ in range(ell):
            c2, d2, x2, s2 = clean.copy(), dirty.copy(), dead.copy(), seen.copy()
            c2[:, a] = q * dirty[:, a]
            d2[:, a] = clean[:, a] + (1 - q - f) * dirty[:, a]
            x2[:, a] += f * dirty[:, a]
            if h:
                old = dirty[:, a] + seen[:, a]
                c2[:, a] = 0
                d2[:, a] = clean[:, a] + h * old
                s2[:, a] = (1 - h) * old
            c2 += c * d2
            d2 = (1 - c) * d2
            clean, dirty, dead, seen = c2 @ P, d2 @ P, x2 @ P, s2 @ P
            dirty[:, target] *= 1 - beta
        keep = np.prod((clean + dirty + dead + seen).sum(1))
        out[target] = (1 - gamma) * (1.0 if on[target] else 1 - keep)
    return out


def test_one_step():
    runs, worst = 200000, 0
    for i, (name, parameters) in enumerate(RULES.items()):
        for L, ell, gamma, k in ((7, 6, 0.4, 12), (7, 12, 0.4, 30), (9, 6, 0.2, 20)):
            rule = (*parameters, 0.1)
            d = output("one_step", rule, L=L, runs=runs, k=k, seed=100 + 10 * i + ell, ell=ell, gamma=gamma)
            p = exact(L, d.start.values, rule, ell, gamma)
            z = (d["count"] / runs - p) / np.sqrt(p * (1 - p) / runs)
            few = runs * p < 20
            if few.any():
                tail = 2 * np.minimum(poisson.cdf(d["count"][few], runs * p[few]), poisson.sf(d["count"][few] - 1, runs * p[few]))
                need(tail.min() > 1e-7, "rare sites", name)
            worst = max(worst, abs(z[~few]).max())
    need(worst < 5, "one step differs from the exact probabilities", worst)
    d = output("one_step", (0, 0, 0.8143, 0, 0.2), L=7, runs=runs, k=30, seed=8, ell=12, gamma=0.4)
    p = exact(7, d.start.values, (1, 0, 0, 0, 0.2), 12, 0.4)
    need((abs(d["count"] / runs - p) / np.sqrt(p * (1 - p) / runs)).max() > 10, "the test does not tell FADE from XOR")
    print(f"one step of every rule agrees with the exact probabilities, largest |z| = {worst:.2f}")


def test_recovery_only():
    """beta = 0: every active site recovers independently, P(T <= t) = [1 - (1-gamma)^t]^k."""
    runs = 100000
    d = output("extinction", (0, 0, 0, 0, 0), L=32, runs=runs, k=20, steps=1000, seed=5, ell=6, gamma=0.4)
    t = np.arange(1, 25)
    p = (1 - 0.6**t) ** 20
    for arm in "CR":
        z = ((d["T"].values[d.arm == arm][:, None] <= t).mean(0) - p) / np.sqrt(p * (1 - p) / runs)
        need(abs(z[runs * np.minimum(p, 1 - p) > 50]).max() < 4.5, "recovery only")
    print("without adoption the extinction times follow the exact law")


def test_arrivals():
    """Every hop that lands on an inactive site is counted once: an inactive site receives ell arrivals per step on average, repeated visits included."""
    d = output("arrivals", (0, 0, 0, 0, 0.1), L=9, runs=100000, k=20, steps=1, seed=9, ell=12, gamma=0.4)
    v = d.groupby("run").n.sum()
    need(abs(v.mean() - 12 * 61) < 5 * v.std() / len(v) ** 0.5, "arrival counts")
    print("arrival counts are complete")


def test_threads():
    for mode, k in (("extinction", 256), ("spreading", None), ("arrivals", 256)):
        a = dict(L=160, runs=60, steps=64, seed=3, ell=6, gamma=0.4, **({"k": k} if k else {}))
        need(run(mode, (1, 0, 0, 0, 0.05), threads=1, **a) == run(mode, (1, 0, 0, 0, 0.05), threads=3, **a), "threads", mode)
    print("the output does not depend on the number of threads")


def test_weights():
    """The rule text built from a rule name gives the contamination probabilities used in the analysis, also at h = 0 and f = 1."""
    for rule, p in (("OR", 0), ("XOR", 0), ("COIN", 0.5), ("COIN", 0), ("COIN", 1), ("FADE", 0.8143), ("FADE", 0), ("FADE", 1)):
        call = [str(SIMULATOR), "weights", f"rule={rule_text(rule, p, 0.05)}", "L=64", "k=256", "runs=100", "seed=4", "ell=6"]
        d = pd.read_csv(io.BytesIO(subprocess.run(call, capture_output=True, check=True).stdout))
        d = d[d.j >= 1]
        w = weights(rule, p, 6)
        z = (d.contaminated / d.packets - w) / np.sqrt(np.maximum(w * (1 - w), 1e-12) / d.packets)
        need(abs(z).max() < 4.5, "contamination probabilities", rule, p, list(d.contaminated / d.packets))
    print("contamination probabilities of every rule text agree with the analysis, also at the limits")


def test_arguments():
    good = dict(L=64, k=5, runs=2, steps=10, seed=1, ell=6, gamma=0.4, rule="0,0,0,0,0,0.04")
    bad = [dict(seed="abc"), dict(seed=-1), dict(seed="1.5"), dict(ell="6.9"), dict(ell=0), dict(ell=22), dict(gamma="nan"), dict(gamma=1), dict(gamma=-0.1), dict(gamma="inf"), dict(L=6),
           dict(L=5000), dict(L="64x"), dict(k=0), dict(k=4096), dict(runs="1e3"), dict(runs=0), dict(runs="9" * 30), dict(steps=0), dict(steps=""), dict(other=1),
           dict(rule="0,0,0,0,0"), dict(rule="0.5,0,0,0,0,0.04"), dict(rule="0,0,nan,0,0,0.04"), dict(rule="0,0,0,0,0,1.5"), dict(rule="0,0.1,0.2,0,0,0.04"), dict(rule="0,0,0,0,1,0.04"), dict(rule="0,0,0,0,0,0.04x")]
    call = lambda mode, a: subprocess.run([str(SIMULATOR), mode, *(f"{k}={v}" for k, v in a.items())], capture_output=True)
    need(call("extinction", good).returncode == 0, "a correct call is refused")
    for b in bad:
        p = call("extinction", {**good, **b})
        need(p.returncode != 0 and not p.stdout and p.stderr, "accepted", b)
    weights_call = {k: v for k, v in good.items() if k != "steps"}
    need(call("weights", weights_call).returncode == 0 and call("weights", dict(weights_call, L=5000)).returncode != 0, "size limit of mode weights")
    for b in (dict(runs=3, batches=2), dict(arms=3), dict(M=2), dict(cap="nan"), dict(switch=3), dict(out="")):
        a = {**{k: v for k, v in good.items() if k != "steps"}, "batches": 1, "out": os.devnull, **b}
        need(call("trajectory", a).returncode != 0, "accepted", b)
    print(f"{len(bad) + 7} malformed calls are refused")


if __name__ == "__main__":
    test_one_step()
    test_recovery_only()
    test_arrivals()
    test_threads()
    test_weights()
    test_arguments()
    print("pass")

"""python tests/test_analysis.py   Estimators on constructed data, refusal of unusable input, and the chain from simulator output to data/."""
import contextlib
import gzip
import io
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import cells as D
import common as C
import estimators as E
import placement_effect as P
import rerun as R
import summarize as S
from common import cells, histogram_moments, moments, need, simulate, weights

TIMES = np.round(8 * 2 ** (np.arange(21) / 2))


def close(a, b, tol=1e-9):
    need(np.allclose(a, b, rtol=tol, atol=tol), a, "differs from", b)


def refused(f, *a, **k):
    try:
        f(*a, **k)
    except ValueError:
        return
    raise AssertionError(f"accepted: {a} {k}")


def test_curvature():
    t = TIMES
    curve = lambda bend: t**0.5 * np.exp(bend * np.log(t / t[-1]) ** 2)
    k = [E.curvature(t, curve(b), t[-1]) for b in (-0.1, 0, 0.1)]
    need(k[0] < 0 < k[2] and abs(k[1]) < 1e-12, "sign of the curvature")
    need(E.curvature(t, np.r_[t[:-1], 0], t[-1]) < -2.5, "a curve that is extinct at the end of the window")


def test_window_ignores_later_times():
    """What happens after the window, also extinction, does not change the curvature or the estimate of the window."""
    t, half = TIMES, TIMES[-1] / 2
    y = t**0.4 * np.exp(-0.02 * np.log(t) ** 2)
    late = t > half
    for tail in (0.0, 1e6, 1e-6):
        changed = np.where(late, tail, y)
        close(E.curvature(t, changed, half), E.curvature(t, y, half), 0)
        need(E.curvature(t, changed, half) > -100, "a curve that is active at the end of the window counts as extinct")
    need(E.curvature(t, np.where(late, 0.0, y), t[-1]) == -1e3, "extinct at the end of the full window")
    rng = np.random.default_rng(3)
    bends = (-0.02, -0.01, 0.01, 0.02)
    curves = [(b, t, np.exp(0.3 * np.log(t) + b * np.log(t) ** 2) * rng.uniform(0.98, 1.02, (30, len(t)))) for b in bends]
    dead = [(b, t, np.where(late, 0.0, a)) for b, t, a in curves]
    a, ra = E.estimate(curves, half, 50, np.random.default_rng(1))
    b, rb = E.estimate(dead, half, 50, np.random.default_rng(1))
    need(np.isfinite(a) and a == b and np.array_equal(ra, rb, equal_nan=True), "the estimate of the half window depends on later times")


def test_root():
    close(E.root([1, 2, 3], [-1, -0.5, 0.5]), 2.5)
    for k in ([1, -1, 1], [-1, 1, -1], [1, 1, 2], [-3, -2, -1], [-1e3, 1, 2], [-1, 0, 1], [-1, np.nan, 1]):
        need(np.isnan(E.root([1, 2, 3], k)), "an ambiguous set of curvatures gives an estimate", k)
    for t, y, w in ((TIMES, np.full(21, np.nan), 8192), (TIMES, -np.ones(21), 8192), (TIMES, np.ones(21), 5000), (TIMES, np.ones(21), 256), (TIMES[::-1], np.ones(21), 8192)):
        refused(E.curvature, t, y, w)


def test_critical_point_uncertainty():
    good = dict(standard_error=1e-5, resamples=2000, valid=1990)
    close(E.statistical_error(0.05, good, good), 2**0.5 * 1e-5 / 2 / 0.05)
    for bad in (dict(good, valid=2), dict(good, valid=1979), dict(good, standard_error=np.nan)):
        refused(E.statistical_error, 0.05, good, bad)
    e = {"decay": 1.0, "spreading": 1.02, "half": 0.97}
    center, gap, systematic = E.combine(e, "decay", "spreading")
    close([center, gap, systematic], [1.01, 0.02 / 1.01, 0.04 / 1.01])
    refused(E.combine, dict(e, half=np.nan), "decay", "spreading")


def test_domains():
    close(E.local_slope([0, 1, 2, 3], [0, 1, 3, 3.5], 1.5), 2)
    close(E.local_slope([0, 1, 2, 3, 4], [0, 9, 9, 10, 12], 3), 2)
    close(E.interpolate([2, 1], [20, 10], 1.25), 12.5)
    for f in (E.interpolate, E.local_slope):
        for a in (([1, 2], [1, 2], 0.9), ([1, 2], [1, 2], 2.1), ([1, 1], [1, 2], 1), ([1, np.nan], [1, 2], 1), ([1, 2], [1, np.inf], 1.5), ([1, 2], [1, 2], np.nan), ([1], [1], 1)):
            refused(f, *a)
    y = lambda v, se=0.001: dict(y=v, se=se)
    for a in ((y(-0.4), y(-0.3), 0, 3), (y(0.4), y(-0.3), 0, 3), (y(0), y(0.3), 0, 3), (y(np.nan), y(0.3), 0, 3), (y(0.4, np.nan), y(0.3), 0, 3), (y(0.4), y(0.3), np.nan, 3), (y(0.4), y(0.3), -1, 3)):
        refused(E.interval, *a)
    points = [dict(tau=90.0, y=0.4), dict(tau=110.0, y=0.45)]
    m = dict(tau=100.0, tau_se=0.1)
    need(E.time_allowance(points, m, 100.0, 3) > 0, "allowance")
    refused(E.time_allowance, points, m, 120.0, 3)
    refused(E.time_allowance, [dict(tau=90.0, y=-0.1), points[1]], m, 100.0, 3)
    c, r, w = np.array([3.0, 2, 1]), np.array([9.0, 1, 0]), np.array([1.0, 0.5, 0.25])
    close(D.placement_discount(c, r, w), 1 - (4.25 / 9.5) / (6 / 10))
    for a in ((c * 0, r, w), (c, r * 0, w), (c, np.array([0.0, 1, 0]), np.array([1.0, 0, 0])), (c, r, w * np.nan), (-c, r, w)):
        refused(D.placement_discount, *a)
    refused(histogram_moments, [5], [1])


def test_interval():
    close(E.bonferroni(84), norm.isf(0.05 / 168))
    point, low, high = E.interval(dict(y=0.44, se=0), dict(y=0.40, se=0), 0.01, 3)
    close([point, low, high], [10, 100 * (1.1 * np.exp(-0.01) - 1), 100 * (1.1 * np.exp(0.01) - 1)])


def test_weights():
    close(weights("XOR", 0, 4), [1, 0, 1, 0])
    close(weights("FADE_0.2", 0.2, 4), [1, 0.8, 0.64, 0.512])
    close(weights("COIN_tot", 0.3, 4), [1, 0.3, 0.3, 0.3])
    need(C.rule_text("COIN", 0, 0.05) == C.rule_text("FADE", 1, 0.05) != C.rule_text("OR", 0, 0.05), "COIN with h = 0")


def test_summaries():
    """The stored distribution of a call equals, time by time, the one of its output, and the moments equal those of the single runs."""
    name = "locate-XOR-160-01"
    d = pd.read_csv(io.BytesIO(simulate("base", cells("discount", "base").loc[name])))
    stored = pd.read_csv(C.data_dir() / "discount" / "base" / "extinction_times.csv.gz")
    stored = stored[stored.cell == name].reset_index(drop=True)
    need(stored.equals(S.extinction(name, d).astype(stored.dtypes)), "distribution of the extinction times")
    for start, column in (("C", "C"), ("R", "R")):
        counts = d["T"][d.arm == start].value_counts()
        need(all(counts.get(t, 0) == n for t, n in zip(stored["T"], stored[column])) and counts.sum() == stored[column].sum(), "count of a time")
        t = d["T"].values[d.arm == start].astype(float)
        m = moments("discount", "base", name)[start]
        close([m["mean"], m["se"], m["longest"], m["runs"]], [t.mean(), t.std(ddof=1) / len(t) ** 0.5, t.max(), len(t)])


def test_batches():
    """Batch sums equal the sums over their runs, and give the same critical point as the single runs."""
    rng = np.random.default_rng(1)
    t, runs = TIMES[:15].astype(int), 400
    single, batched = [], []
    for b in (-0.03, -0.015, 0.015, 0.03):
        n = rng.poisson(np.exp(2 + 0.4 * np.log(t) + b * np.log(t) ** 2) * rng.uniform(0.5, 1.5, (runs, 1)))
        d = pd.DataFrame(dict(run=np.repeat(np.arange(runs), len(t)), t=np.tile(t, runs), n=n.ravel()))
        s = S.critical("x", d, runs)
        sums = s.filter(regex="^b").values
        need(sums.shape == (len(t), 100), "number of batches")
        for j in range(100):
            need((sums[:, j] == n[j::100].sum(0)).all(), "batch", j)
        single.append((b, t.astype(float), n.astype(float)))
        batched.append((b, t.astype(float), sums.T * (100 / runs)))
    for w in (t[-1], t[-1] / 2):
        a, b = E.estimate(single, w)[0], E.estimate(batched, w)[0]
        need(np.isfinite(a), "no critical point")
        close(a, b, 1e-12)
    need(S.critical("x", d[d.run < 96], 96).filter(regex="^b").shape[1] == 96, "fewer runs than batches")


def test_rerun_states():
    """Different, damaged and failed outputs are told apart, kept apart, and found again after a restart."""
    names = ["first_step-160", "calibration-160", "first_step-320"]
    listed = cells("discount", "base")
    right = {n: f"output of {n}".encode() for n in names}
    keep = listed.sha256.copy()
    try:
        for n in names:
            listed.loc[n, "sha256"] = C.sha256(right[n])
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(folder)
            file = lambda n: folder / "discount" / "base" / f"{n}.csv.gz"
            calls = []

            def run(setting, row, wrong=(), broken=()):
                calls.append(row["cell"])
                if row["cell"] in broken:
                    raise subprocess.CalledProcessError(3, "simulator")
                return b"other" if row["cell"] in wrong else right[row["cell"]]

            first = R.rerun("discount", "base", names, folder, lambda s, r: run(s, r, wrong=names[:1], broken=names[1:2]))
            need(first == dict(zip(names, ("different", "failed", "identical"))) and R.exit_code(first.values()) == 2, "states", first)
            need(not file(names[0]).exists() and (folder / "different" / "discount" / "base" / f"{names[0]}.csv.gz").exists(), "a different output must be kept apart")
            file(names[2]).write_bytes(gzip.compress(b"altered"))
            calls.clear()
            second = R.rerun("discount", "base", names, folder, lambda s, r: run(s, r, wrong=names[:1]))
            need(calls == names and R.exit_code(second.values()) == 1, "a restart must run different, failed and altered outputs again", calls, second)
            file(names[2]).write_bytes(b"not a gzip file")
            calls.clear()
            third = R.rerun("discount", "base", names, folder, run)
            need(calls == [names[0], names[2]] and R.exit_code(third.values()) == 0 and not list((folder / "different").rglob("*.gz")), "a restart must skip only verified outputs", calls)
    finally:
        listed["sha256"] = keep


def test_own_runs():
    clustered, random = [10, 12, 14, 12], [20, 22, 18, 20, 20]
    e = P.placement_effect(clustered, random)
    k = 12 / 20
    se = k * np.hypot(np.std(clustered, ddof=1) / 2 / 12, np.std(random, ddof=1) / 5**0.5 / 20)
    close([e["y"], e["standard_error"], e["low"], e["high"]], [0.4, se, 1 - k * np.exp(norm.isf(0.025) * se / k), 1 - k * np.exp(-norm.isf(0.025) * se / k)])
    for a in (([10], random), ([10, np.nan], random), ([10, -1], random)):
        refused(P.placement_effect, *a)
    refused(P.placement_effect, clustered, random, step_limit=21)
    refused(P.placement_effect, clustered, random, level=1)
    rng = np.random.default_rng(2)
    hits = sum(e["low"] <= 0.4 <= e["high"] for e in (P.placement_effect(rng.exponential(60, 300), rng.exponential(100, 200)) for _ in range(1000)))
    need(925 <= hits <= 972, "coverage of the 95% interval", hits)
    d = pd.read_csv(ROOT / "examples" / "extinction_times.csv")
    c, r = P.read(ROOT / "examples" / "extinction_times.csv")
    need(len(c) + len(r) == len(d) and 0 < P.placement_effect(c, r)["y"] < 1, "example file")


def test_results_are_protected():
    refused(C.save, {"x": [dict(a=1)]}, C.RESULTS)
    refused(C.save, {"x": [dict(a=1)]}, C.RESULTS / "summaries")
    need(not (C.RESULTS / "x.csv").exists(), "a file was written into results/")
    before = {f: f.stat().st_mtime_ns for f in (C.ROOT / "data").rglob("*") if f.is_file()}
    for folder in (C.ROOT / "data", C.ROOT / "data" / "main", C.RESULTS, C.RESULTS / "summaries" / "new"):
        refused(C.new_output, folder)
        refused(S.main, C.ROOT / "no_such_raw_folder", folder)
    with tempfile.TemporaryDirectory() as t:
        need(C.new_output(t) == Path(t).resolve(), "a new folder was refused")
    need(before == {f: f.stat().st_mtime_ns for f in (C.ROOT / "data").rglob("*") if f.is_file()}, "a file in data/ was changed")


def test_interval_counts():
    """An interval end at zero counts as including zero; missing ends are refused."""
    import text_numbers as N

    need(N.includes_zero([(1, 0, 2), (-1, -2, 0), (1, 0.1, 2), (-1, -2, -0.1), (0, -1, 1)]) == 3, "intervals that include zero")
    refused(N.includes_zero, [(1, np.nan, 2)])
    refused(N.includes_zero, [(1, 2, 1)])


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(name[5:].replace("_", " "), "ok")
    print("pass")

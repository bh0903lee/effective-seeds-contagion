"""python equal_perimeter/tests/test_statistics.py   (after bash build.sh)

Tests of the program shapes that run several million contagions: exact laws without activation and on the 3 x 3 torus, the initial slope
of the mean number of active sites, survival from one site in both modes, and the runs selected by the mode dual. Every check prints PASS
or FAIL with its key numbers; the exit code is 1 if a check failed."""
import sys

import numpy as np

from helpers import CONTACT, COORDS, LAM, SHAPES, TMP, G, batch_se, call, report, run, sites_file

import analyze  # noqa: E402
from readers import read_contact, read_direct, read_dual  # noqa: E402


def test_no_activation():
    runs, k = 200000, 256
    call(SHAPES, mode="direct", L=640, runs=runs, batches=100, seed=7001, dt="0.25", cap=4000, coords=COORDS / "U.txt", out=TMP / "l0.bin", **{"lambda": 0})
    d = read_direct(TMP / "l0.bin")
    t = np.arange(d["alive"].shape[1]) * 0.25
    n, se = batch_se(d["n"], runs)
    use = (t > 0) & (t <= 6)
    zn = np.abs((n - k * np.exp(-t))[use] / se[use]).max()
    F = 1 - d["alive"].sum(0) / runs
    exact = (1 - np.exp(-t)) ** k
    mid = (exact > 0.01) & (exact < 0.99)
    zF = np.abs((F - exact)[mid] / np.sqrt(exact[mid] * (1 - exact[mid]) / runs)).max()
    ET, sd = sum(1 / i for i in range(1, k + 1)), np.sqrt(sum(1 / i**2 for i in range(1, k + 1)))
    zT = (d["T"].mean() - ET) / (sd / np.sqrt(runs))
    report("lambda = 0", zn < 4.5 and zF < 4.5 and abs(zT) < 4.5, f"mean T {d['T'].mean():.5f} vs {ET:.5f} (z {zT:.2f}); max |z| of n(t) - k e^-t {zn:.2f}; of F(t) - (1-e^-t)^k {zF:.2f}")


def exact_L3(lam, start, times):
    """(F, n) at the given times from the generator on the 512 states of the 3 x 3 torus."""
    from scipy.linalg import expm
    L, c = 3, lam / 4
    nb = [[((x + 1) % L) * L + y, ((x - 1) % L) * L + y, x * L + (y + 1) % L, x * L + (y - 1) % L] for x in range(L) for y in range(L)]
    Gm = np.zeros((512, 512))
    for s in range(512):
        for v in range(9):
            if s >> v & 1:
                Gm[s, s ^ (1 << v)] += 1
            else:
                d = sum(s >> u & 1 for u in nb[v])
                if d:
                    Gm[s, s | (1 << v)] += c * d
        Gm[s, s] = -Gm[s].sum()
    s0 = sum(1 << (x * L + y) for x, y in start)
    size = np.array([bin(s).count("1") for s in range(512)])
    out = []
    for t in times:
        p = expm(Gm * t)[s0]
        out.append((p[0], p @ size))
    return out


def test_L3():
    lam, runs = 0.85 * 1.64877, 4000000
    exact = exact_L3(lam, [(0, 0), (0, 2)], (1, 2))
    given = [(0.23052441, 1.93026543), (0.40973421, 1.68808757)]  # the same values from an independent calculation
    gap = max(abs(a - b) for x, y in zip(exact, given) for a, b in zip(x, y))
    call(SHAPES, mode="direct", L=3, runs=runs, batches=100, seed=7002, dt=1, cap=100000, coords=sites_file("l3.txt", [(0, 0), (0, 2)]), out=TMP / "l3.bin", **{"lambda": LAM})
    d = read_direct(TMP / "l3.bin")
    n, se = batch_se(d["n"], runs)
    F = 1 - d["alive"].sum(0) / runs
    z = []
    for j, (Fe, ne) in zip((1, 2), exact):
        z += [(F[j] - Fe) / np.sqrt(Fe * (1 - Fe) / runs), (n[j] - ne) / se[j]]
    report("L = 3 exact values", gap < 6e-9 and max(map(abs, z)) < 4.5,
           f"generator: F,n = {exact[0][0]:.8f},{exact[0][1]:.8f} (t=1) {exact[1][0]:.8f},{exact[1][1]:.8f} (t=2), largest difference from the independent values {gap:.1e}; "
           f"simulation F(1)={F[1]:.5f} F(2)={F[2]:.5f} n(1)={n[1]:.5f} n(2)={n[2]:.5f}, z = " + ", ".join(f"{v:.2f}" for v in z))


def test_slope():
    runs, dt, c = 1000000, 0.05, 0.85 * 1.64877 / 4
    info = G.checked()[1]
    n, se, text, ok = {}, {}, [], True
    for i, name in enumerate(("U", "V", "S")):
        call(SHAPES, mode="direct", L=640, runs=runs, batches=100, seed=7010 + i, dt=dt, cap=400000, coords=COORDS / f"{name}.txt", out=TMP / "slope.bin", **{"lambda": LAM})
        d = read_direct(TMP / "slope.bin")
        n[name], se[name] = batch_se(d["n"][:, :8], runs)
        g = info[name]
        exact = -g["k"] + c * g["P"]
        # slope from the first recorded time, after removing the known second and third order terms
        s = (n[name][1] - g["k"] - g["n2"] * dt**2 / 2 - g["n3"] * dt**3 / 6) / dt
        e = se[name][1] / dt
        ok &= abs(s - exact) < 4 * e + 0.05 and abs(exact - g["n1"]) < 1e-9
        text.append(f"{name}: {s:.3f} ± {e:.3f} vs {exact:.3f}")
    t = np.arange(8) * dt
    gap = n["U"] - n["V"] - (info["U"]["n3"] - info["V"]["n3"]) * t**3 / 6
    z = np.abs(gap[1:5] / np.hypot(se["U"], se["V"])[1:5]).max()
    report("initial slope of n_A(t)", ok and z < 4.5, "; ".join(text) + f"; n_U - n_V follows the third-order term up to t = 0.2: max |z| {z:.2f} (n_U - n_V at t = 0.2: {n['U'][4] - n['V'][4]:.4f})")


def test_single_site():
    runs = 4000000
    one = sites_file("single.txt", [(320, 320)])
    a = dict(L=640, runs=runs, batches=100, dt=4, **{"lambda": LAM})
    call(SHAPES, mode="direct", seed=7020, cap=5000, coords=one, out=TMP / "k1.bin", **a)
    call(SHAPES, mode="dual", seed=7021, nt=24, select=1000000000, starts=f"{one},{COORDS / 'U.txt'}", out=TMP / "k1d.bin", **a)
    d, u = read_direct(TMP / "k1.bin"), read_dual(TMP / "k1d.bin")
    pad = lambda x: np.concatenate([x, np.zeros((len(x), 25), int)], 1)[:, :25]
    A, Bv = pad(d["alive"]).sum(0), u["alive"].sum(0)
    j = np.arange(1, 25)
    p = (A[j] + Bv[j]) / (2 * runs)
    se_new = np.sqrt(p * (1 - p) / runs)
    z = [(A[j] - Bv[j]) / runs / (np.sqrt(2) * se_new)]
    text = f"S_1(48): direct {A[12] / runs:.6f}, dual {Bv[12] / runs:.6f}"
    try:  # S_1 of ancestor_clusters/, if its output is there
        old, old_b, _ = analyze.stored_S1(np.arange(25) * 4.0)
        se_old = old_b[:, j].std(0, ddof=1)
        z += [(A[j] / runs - old[j]) / np.hypot(se_new, se_old), (Bv[j] / runs - old[j]) / np.hypot(se_new, se_old)]
        text += f", ancestor_clusters {old[12]:.6f}"
    except (ValueError, OSError):
        text += " (output C1-0.15 of ancestor_clusters/ is missing: not compared)"
    k = 256
    exact = np.array_equal(u["sums"][:, :, 0], u["sizes"]) and np.array_equal(u["used"], u["alive"])  # A of one site: X = |K|
    start = np.array_equal(u["sums"][:, 0, 1], k * u["used"][:, 0]) and u["alive"][:, 0].sum() == runs  # t = 0: X = k
    bounds = bool(np.all(u["sums"][:, :, 1] >= k * u["used"]) and np.all(u["sums"][:, :, 1] <= k * u["sizes"]))
    zmax = max(np.abs(v).max() for v in z)
    report("single site: survival in the modes direct and dual", zmax < 4.5 and exact and start and bounds,
           text + f"; max |z| over t = 4..96 of the {len(z)} differences {zmax:.2f}; X = |K| for a one-site start: {exact}; H(0) = k: {start}; k <= X <= k|K|: {bounds}")


def test_selection():
    """The runs used by the dual mode, recomputed from contact_process: it stores T of every run and, with shapes=, the active
    sets at one time in the order of the runs (k=1 start=cluster draws the start site with the first random number, as the dual mode)."""
    names = ["U", "V", "W", "S", "Vp"]
    A = {n: [tuple(map(int, l.split())) for l in (COORDS / f"{n}.txt").read_text().splitlines()] for n in names}
    a = dict(L=640, runs=1000000, batches=100, seed=4711, dt=4, **{"lambda": LAM})
    ok_all, text = True, []
    for jt, select in ((6, 7), (12, 3), (20, 1000)):
        call(CONTACT, k=1, start="cluster", cap=100000, times=jt, shapes=TMP / "sets.bin", out=TMP / "sel_old.bin", **a)
        call(SHAPES, mode="dual", nt=24, select=select, starts=",".join(str(COORDS / f"{n}.txt") for n in names), out=TMP / "sel.bin", **a)
        T, u = read_contact(TMP / "sel_old.bin")["T"], read_dual(TMP / "sel.bin")
        ids = np.flatnonzero(T > jt * 4)
        raw, sets, p = np.fromfile(TMP / "sets.bin", "<i4"), [], 0
        while p < len(raw):
            n = raw[p]
            sets.append([tuple(v) for v in raw[p + 1:p + 1 + 2 * n].reshape(n, 2)])
            p += 1 + 2 * n
        used, sums, products, other = np.zeros(100, int), np.zeros((100, 5), int), np.zeros((100, 5, 5), int), np.zeros((100, 5), int)
        if len(sets) != len(ids):
            ok_all = False
            continue
        for i, K in zip(ids, sets):
            b = i % 100
            if used[b] >= select:
                continue
            used[b] += 1
            X = np.array([len({(ax - zx, ay - zy) for ax, ay in A[n] for zx, zy in K}) for n in names])
            sums[b] += X
            products[b] += np.outer(X, X)
            other[b] += [len({(ax + zx, ay + zy) for ax, ay in A[n] for zx, zy in K}) for n in names]
        ok = np.array_equal(used, u["used"][:, jt]) and np.array_equal(sums, u["sums"][:, jt]) and np.array_equal(products, u["products"][:, jt])
        ok &= np.array_equal(u["used"], np.minimum(u["alive"], select)) and not np.array_equal(other, sums)
        ok_all &= bool(ok)
        text.append(f"t={4 * jt} select={select}: {len(ids)} active, {used.sum()} used, cap active in {(np.bincount(ids % 100, minlength=100) > select).sum()} batches, identical {bool(ok)}")
    report("selection rule: first `select` active runs by run number, per batch and time", ok_all, "; ".join(text) + "; sums and products of X recomputed in Python; |A+K| would not match")


if __name__ == "__main__":
    sys.exit(run([test_no_activation, test_L3, test_slope, test_single_site, test_selection]))

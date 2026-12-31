"""python equal_perimeter/tests/test_equal_perimeter.py   (after bash build.sh)

Tests of the program shapes and of analyze.py that take seconds: geometry of the starts, overlap numbers against direct counts, rejected
input, the same runs as ancestor_clusters/contact_process, independence of the recording interval and of the number of threads, the
estimators on constructed outputs with known answers, the seeds, and the list of calls. Every check prints PASS or FAIL with its key
numbers; the exit code is 1 if a check failed."""
import json
import sys

import numpy as np
import pandas as pd

from helpers import CONTACT, COORDS, LAM, ROOT, SHAPES, THREADS, TMP, G, call, report, run, sites_file

import analyze  # noqa: E402
import design  # noqa: E402
from readers import read_contact, read_direct, read_dual  # noqa: E402

M = (1 << 64) - 1


def overlap(L, A, K):
    return int(call(SHAPES, mode="overlap", L=L, coords=A, kset=K))


def oracle(L, A, K):
    """Number of translations r of the torus for which A + r meets K, by trying every r."""
    A, K = [(x % L, y % L) for x, y in A], {(x % L, y % L) for x, y in K}
    return sum(any(((x + rx) % L, (y + ry) % L) in K for x, y in A) for rx in range(L) for ry in range(L))


def test_geometry():
    coords, info = G.checked()
    ok = True
    for n in G.ORDER:
        out = call(SHAPES, mode="direct", L=640, runs=100, batches=100, seed=1, dt=2, cap=5000, coords=COORDS / f"{n}.txt", out=TMP / "g.bin", **{"lambda": LAM})
        d = read_direct(TMP / "g.bin")["geometry"]
        ok &= all(d[k] == info[n][k] for k in ("k", "P", "Q", "components", "active", "inactive")) and f"k={info[n]['k']} P={info[n]['P']} Q={info[n]['Q']}" in out
        ok &= [tuple(map(int, l.split())) for l in (COORDS / f"{n}.txt").read_text().splitlines()] == coords[n]
    u = info["U"]
    report("geometry", ok, f"asserts hold; C++ recomputes k={u['k']} P={u['P']} Q={u['Q']} hist={u['active'][2:]},{u['inactive'][1:3]} for the combs; "
                           f"n'={u['n1']:.4f} n''={u['n2']:.4f} n'''={u['n3']:.3f} (U) {info['V']['n3']:.3f} (V)")


def test_overlap():
    raw = G.starts()
    file = {n: COORDS / f"{n}.txt" for n in G.ORDER}
    two, three = sites_file("k2.txt", [(0, 0), (3, 0)]), sites_file("k3.txt", [(0, 0), (1, 0), (0, 1)])
    minus = sites_file("k3m.txt", [(0, 0), (-1, 0), (0, -1)])
    second = sites_file("ksecond.txt", G.SECOND)
    X2 = {n: overlap(640, file[n], two) for n in G.ORDER}
    X7 = {n: overlap(640, file[n], second) for n in G.ORDER}
    ok = X2 == dict(U=454, C6=454, C4=454, V=406, W=406, S=304, Vp=406) and X7 == dict(U=638, C6=658, C4=618, V=634, W=654, S=440, Vp=630)
    a, b = overlap(640, file["U"], three), overlap(640, file["U"], minus)
    ok &= (a, b) == (386, 383)
    report("overlap fixed values", ok, f"K={{(0,0),(3,0)}}: U {X2['U']} V {X2['V']}; second set: {list(X7.values())}; |U-K|={a}, |U+K|={b}")

    rng = np.random.default_rng(5)
    ok, cases = True, 0
    one = sites_file("one.txt", [(5, -3)])
    ok &= overlap(640, file["V"], one) == 256 and overlap(640, file["U"], sites_file("empty.txt", [])) == 0
    for trial in range(6):  # translations of A and of K across the seams, negative coordinates, repeated sites of K
        K = [tuple(int(v) for v in rng.integers(-4, 5, 2)) for _ in range(int(rng.integers(2, 12)))]
        s, s2 = rng.integers(-700, 700, 2), rng.integers(-700, 700, 2)
        base = overlap(640, sites_file("a.txt", raw["V"]), sites_file("k.txt", K))
        moved = overlap(640, sites_file("a.txt", [(x + s[0], y + s[1]) for x, y in raw["V"]]), sites_file("k.txt", [(x + s2[0], y + s2[1]) for x, y in K]))
        again = overlap(640, sites_file("a.txt", [(x + 630, y + 631) for x, y in raw["V"]]), sites_file("k.txt", K + K[:2]))
        distinct = len(set(K))
        ok &= base == moved == again == G.overlap(set(raw["V"]), K, 640) and max(256, distinct) <= base <= 256 * distinct
        ok &= overlap(640, one, sites_file("k.txt", K)) == distinct
        cases += 1
    for L in (5, 7, 12):  # small torus: every translation tried
        for trial in range(8):
            A = list({tuple(int(v) for v in rng.integers(0, L, 2)) for _ in range(int(rng.integers(1, 2 * L)))})
            A = [(x - L * int(rng.integers(0, 2)), y + L * int(rng.integers(0, 2))) for x, y in A]
            K = [tuple(int(v) for v in rng.integers(-2 * L, 2 * L, 2)) for _ in range(int(rng.integers(1, L + 3)))]
            ok &= overlap(L, sites_file("a.txt", A), sites_file("k.txt", K)) == oracle(L, A, K)
            cases += 1
        full = [(x, y) for x in range(L) for y in range(L)]
        ok &= overlap(L, sites_file("a.txt", full), sites_file("k.txt", [(1, -1)])) == L * L
    report("overlap against the count over all translations", ok, f"{cases} random cases (wrap, negative coordinates, repeats, one site, empty K, full lattice)")


def test_rejects():
    common = dict(mode="direct", L=16, runs=100, batches=100, seed=1, dt=1, cap=5000, out=TMP / "bad.bin", **{"lambda": LAM})
    a = call(SHAPES, expect_fail="repeated site", coords=sites_file("dup.txt", [(1, 1), (2, 2), (1, 1)]), **common)
    b = call(SHAPES, expect_fail="repeated site", coords=sites_file("dup.txt", [(1, 1), (17, -15)]), **common)
    (TMP / "junk.txt").write_text("1 2\n3 x\n")
    c = call(SHAPES, expect_fail="not a list of integer pairs", coords=TMP / "junk.txt", **common)
    (TMP / "odd.txt").write_text("1 2\n3\n")
    c &= call(SHAPES, expect_fail="not a list of integer pairs", coords=TMP / "odd.txt", **common)
    d = call(SHAPES, expect_fail="repeated site", mode="dual", L=16, runs=100, batches=100, seed=1, dt=1, nt=3, select=5, starts=TMP / "dup.txt", out=TMP / "bad.bin", **{"lambda": LAM})
    late = dict(common, L=640, cap=3, coords=COORDS / "U.txt", out=TMP / "late.bin")
    (TMP / "late.bin").unlink(missing_ok=True)
    e = call(SHAPES, expect_fail="reached the end of the recorded times", **late) and not (TMP / "late.bin").exists()
    e &= call(SHAPES, expect_fail="too large", **dict(common, L=8192, runs=10**12, coords=COORDS / "U.txt"))
    report("bad input rejected", a and b and c and d and e, f"each with its own error message: repeated site {a}, repeated modulo L {b}, malformed file {c}, repeated site in dual {d}, "
                                                           f"run active at the cap (no file written) and sums out of range {e}")


def test_same_as_contact_process():
    L, runs = 16, 20000
    coords = sites_file("full16.txt", [(v // L, v % L) for v in range(L * L)])
    a = dict(L=L, runs=runs, batches=100, seed=424242, dt="0.5", cap=200000, **{"lambda": LAM})
    call(CONTACT, k=L * L, start="full", out=TMP / "old.bin", **a)
    call(SHAPES, mode="direct", coords=coords, out=TMP / "new.bin", **a)
    old, new = read_contact(TMP / "old.bin"), read_direct(TMP / "new.bin")
    same_T = old["T"].tobytes() == new["T"].tobytes()
    same_n = np.array_equal(old["alive"], new["alive"]) and np.array_equal(old["n"], new["n"])
    report("direct = contact_process with start=full, L=16, same seed", same_T and same_n and new["geometry"]["P"] == 0,
           f"{runs} extinction times bit-identical: {same_T}; active runs and sites at all {new['alive'].shape[1]} times identical: {same_n}; mean T {new['T'].mean():.4f}")

    a = dict(L=640, runs=1000000, batches=100, seed=31337, dt=4, **{"lambda": LAM})
    call(CONTACT, k=1, start="random", cap=200000, out=TMP / "old1.bin", **a)
    call(SHAPES, mode="dual", nt=24, select=50, starts=COORDS / "U.txt", out=TMP / "new1.bin", **a)
    old, new = read_contact(TMP / "old1.bin"), read_dual(TMP / "new1.bin")
    pad = lambda x: np.concatenate([x, np.zeros((len(x), 25), int)], 1)[:, :25]
    ok = np.array_equal(pad(old["alive"]), new["alive"]) and np.array_equal(pad(old["n"]), new["sizes"])
    report("dual = contact_process with k=1 start=random, L=640, same seed", ok, f"active runs and sums of |K| identical at 25 times x 100 batches; survivors at t=48: {new['alive'][:, 12].sum()}")


def test_dt():
    a = dict(mode="direct", L=640, runs=3200, batches=100, seed=99, coords=COORDS / "V.txt", **{"lambda": LAM})
    d = {}
    for dt, cap in (("2", 5000), ("0.5", 20000), ("4", 2500)):
        call(SHAPES, dt=dt, cap=cap, out=TMP / f"dt{dt}.bin", **a)
        d[dt] = read_direct(TMP / f"dt{dt}.bin")
    T = d["2"]["T"]
    same_T = all(x["T"].tobytes() == T.tobytes() for x in d.values())
    m = d["4"]["alive"].shape[1]
    same = all(np.array_equal(d[u][key][:, ::s][:, :m], d["4"][key]) for key in ("alive", "n") for u, s in (("2", 2), ("0.5", 8)))
    batch = np.arange(len(T)) % 100
    counted = all(np.array_equal(x["alive"], np.stack([np.bincount(batch[T > j * x["dt"]], minlength=100) for j in range(x["alive"].shape[1])], 1)) for x in d.values())
    b = dict(mode="dual", L=640, runs=200000, batches=100, seed=98, select=20, starts=f"{COORDS / 'U.txt'},{COORDS / 'S.txt'}", **{"lambda": LAM})
    call(SHAPES, dt=4, nt=24, out=TMP / "u4.bin", **b)
    call(SHAPES, dt=2, nt=48, out=TMP / "u2.bin", **b)
    u4, u2 = read_dual(TMP / "u4.bin"), read_dual(TMP / "u2.bin")
    dual = all(np.array_equal(u2[key][:, ::2], u4[key]) for key in ("alive", "sizes", "used", "sums", "products"))
    # an extinction time that is exactly a recorded time: that run is not active at it
    c = dict(mode="direct", L=16, runs=100, batches=100, seed=97, cap=100000, coords=sites_file("single16.txt", [(3, 3)]), **{"lambda": 0})
    call(SHAPES, dt=1, out=TMP / "tie.bin", **c)
    first = read_direct(TMP / "tie.bin")["T"][0]
    call(SHAPES, dt=repr(float(first)), out=TMP / "tie.bin", **c)
    tie = read_direct(TMP / "tie.bin")
    exact = tie["dt"] == first == tie["T"][0] and list(tie["alive"][0, :2]) == [1, 0]
    report("extinction exactly at a recorded time", exact, f"dt = T of run 0 = {first!r}: active runs of its batch at times 0, dt: {list(tie['alive'][0, :2])}")
    report("dt invariance", same_T and same and counted and dual, f"T bit-identical for dt = 0.5, 2, 4: {same_T}; states at common times identical: {same}; "
                                                                 f"active runs = #(T > t) in every batch: {counted}; dual output at common times identical for dt = 2, 4: {dual}")


def test_threads():
    a = dict(mode="direct", L=640, runs=6400, batches=100, seed=55, dt=2, cap=5000, coords=COORDS / "W.txt", **{"lambda": LAM})
    b = dict(mode="dual", L=640, runs=400000, batches=100, seed=56, dt=4, nt=24, select=30, starts=",".join(str(COORDS / f"{n}.txt") for n in G.ORDER), **{"lambda": LAM})
    out = {}
    for threads in (1, 7, THREADS):
        call(SHAPES, threads=threads, out=TMP / "td.bin", **a)
        call(SHAPES, threads=threads, out=TMP / "tu.bin", **b)
        out[threads] = ((TMP / "td.bin").read_bytes(), (TMP / "tu.bin").read_bytes())
    ok = len(set(out.values())) == 1
    u = read_dual(TMP / "tu.bin")
    capped = int((u["used"] < u["alive"]).sum())
    report("1 thread = many threads", ok, f"direct ({len(out[1][0])} bytes) and dual ({len(out[1][1])} bytes) outputs byte-identical for 1, 7 and {THREADS} threads; "
                                         f"the selection cap was active in {capped} of {u['used'].size} batch-time cells")


def write_dual(file, alive, sizes, used, sums, products, runs, select, k, hashes):
    batches, N, S = sums.shape
    head = np.array([41112, batches, runs, N - 1, select, 640, S, 0], "<i8")
    with open(file, "wb") as h:
        for x in (head, np.array([1.4014545, 4.0], "<f8"), np.array([1], "<u8"), np.array(k, "<i8"), np.array(hashes, "<u8"), alive, sizes, used, sums, products):
            h.write(np.ascontiguousarray(x).tobytes())


def write_direct(file, T, batches, dt):
    runs, batch = len(T), np.arange(len(T)) % batches
    length = int(T.max() / dt) + 1
    alive = np.stack([np.bincount(batch[T > j * dt], minlength=batches) for j in range(length)], 1)
    with open(file, "wb") as h:
        for x in (np.array([41111, batches, runs, length, 100000, 640] + [0] * 14, "<i8"), np.array([1.4014545, dt], "<f8"), np.array([1, 0], "<u8"),
                  np.stack([alive, 3 * alive], 1).astype("<i8"), T.astype("<f8")):
            h.write(np.ascontiguousarray(x).tobytes())


def test_estimators():
    """Synthetic outputs with known answers: F_A = F_U^r exactly (Gumbel times) and H_A/H_U = r exactly."""
    ORDER = list(G.ORDER)
    rng = np.random.default_rng(17)
    batches, N, select, per = 100, 25, 50, 200
    r_of = dict(U=1.0, C6=1.0, C4=1.0, V=0.75, W=0.75, S=0.5, Vp=0.75)
    alive = rng.integers(0, 121, (batches, N))
    alive[:, 0], alive[:3, 5] = per, 0
    used = np.minimum(alive, select)
    sums, products, raw = np.zeros((batches, N, 7), int), np.zeros((batches, N, 7, 7), int), {}
    for b in range(batches):
        for t in range(N):
            XU = 4 * rng.integers(100, 200, used[b, t])
            noise = 4 * rng.integers(-10, 11, used[b, t])
            X = np.stack([XU, XU + noise, XU, 3 * XU // 4, 3 * XU // 4 + noise // 4, XU // 2, 3 * XU // 4], 1)
            raw[b, t] = X
            sums[b, t], products[b, t] = X.sum(0), X.T @ X
    folder = TMP / "synthetic"
    folder.mkdir(exist_ok=True)
    write_dual(folder / "dual.bin", alive, 8 * alive, used, sums, products, batches * per, select, [256] * 7, [0] * 7)
    dual = analyze.Dual(folder / "dual.bin")
    W0 = analyze.weights(0, batches)
    j = 12  # t = 48
    H = sums[:, j].sum(0) / used[:, j].sum()
    with np.errstate(all="ignore"):
        naive = np.nanmean(sums[:, j, 0] / used[:, j])
    ok = np.allclose(dual.H[j], H, rtol=1e-13) and abs(naive - H[0]) > 1e-3  # ratio of sums, not the mean of batch means
    ok &= np.allclose(dual.Hb[5, j], (W0[5] @ sums[:, j]) / (W0[5] @ used[:, j]), rtol=1e-13) and np.isclose(dual.S1b[5, j], W0[5] @ alive[:, j] / (batches * per), rtol=1e-13)
    dH, dHb = dual.d_H("V", "U")
    back = dual.d_H("U", "V")[0]
    ok &= np.allclose(dH, np.log(0.75), atol=1e-12) and np.allclose(dHb, np.log(0.75), atol=1e-12) and np.allclose(back, -np.log(0.75), atol=1e-12)
    ok &= np.allclose(dual.d_H("Vp", "V")[0], 0, atol=1e-12) and np.allclose(dual.d_H_delta("V", "U"), 0, atol=1e-7)
    X = np.concatenate([raw[b, j] for b in range(batches)])
    hand = np.sqrt(np.mean((X[:, 1] / X[:, 1].mean() - X[:, 0] / X[:, 0].mean()) ** 2) / len(X))
    delta = dual.d_H_delta("C6", "U")[11]
    ok &= np.isclose(delta, hand, rtol=1e-9) and np.isclose(delta, analyze.stat(*[x[..., 11] for x in dual.d_H("C6", "U")])[1], rtol=0.25)
    report("estimators of the dual sample on synthetic data", bool(ok), f"H = sum X / sum m ({H[0]:.3f}; mean of batch means would be {naive:.3f}); resample 5 by hand; d_H(V,U) = ln 0.75 exactly; "
                                                                   f"delta-method error of d_H(C6,U) {delta:.2e} = by hand {hand:.2e}")
    # check of the stored design: the header of the synthetic file is not that of a stage, and used must be min(alive, select)
    try:
        analyze.check_dual(dual, "smoke")
        rejected = False
    except ValueError:
        rejected = True
    report("dual output with other arguments is rejected", rejected, "check_dual raises for the synthetic file")

    runs = batches * 2000
    direct, Ts = {}, {}
    for i, n in enumerate(ORDER):
        u = np.random.default_rng(100 + i).random(runs)
        Ts[n] = np.maximum(45 + 12 * np.log(r_of[n]) - 12 * np.log(-np.log(u)), 1e-3)
        write_direct(folder / f"direct_{n}.bin", Ts[n], batches, 2.0)
        direct[n] = analyze.Direct(folder / f"direct_{n}.bin", n)
    k = 11  # index of t = 48 in TIMES
    U, V = direct["U"], direct["V"]
    ok = analyze.TIMES[k] == 48 and np.isclose(U.F[k], np.mean(Ts["U"] <= 48), rtol=1e-13) and np.isclose(V.F[k], np.mean(Ts["V"] <= 48), rtol=1e-13)
    WV = analyze.weights(1 + ORDER.index("V"), batches)
    count = np.bincount(np.arange(runs) % batches, Ts["V"] <= 48, batches)
    ok &= np.isclose(V.Fb[7, k], WV[7] @ count / runs, rtol=1e-12) and not np.array_equal(WV, analyze.weights(1, batches))
    ok &= np.isclose(V.mean_b[7], WV[7] @ np.bincount(np.arange(runs) % batches, Ts["V"], batches) / runs, rtol=1e-12)
    q = analyze.pair_arrays(dual, direct, "V", "U")
    rows = analyze.pair_rows(dual, direct, "V", "U", q)
    r = rows[k]
    FU = np.exp(-np.exp(-(48 - 45) / 12))
    dS = np.log((1 - FU**0.75) / (1 - FU))
    z = [(r["d_F"] - np.log(0.75)) / r["d_F_se"], r["D"] / r["D_se"], (r["R"] - 1) / r["R_se"], (r["d_S"] - dS) / r["d_S_se"]]
    ok &= max(map(abs, z)) < 4 and r["d_F"] < 0 and V.F[k] > U.F[k] and r["d_H"] < 0 and abs(r["D_S"] - (dS - np.log(0.75))) < 4 * r["D_S_se"] and abs(r["D_S"]) > 10 * r["D_S_se"]
    ok &= np.isclose(r["d_F_se_delta"], r["d_F_se"], rtol=0.25) and np.isclose(r["R_se_delta"], np.hypot(r["d_F_se_delta"] / r["d_H"], r["d_F"] * r["d_H_se_delta"] / r["d_H"] ** 2))
    ok &= np.isclose(r["I"], np.log(V.n[k] / U.n[k]) - np.log(0.75), atol=1e-12) and r["R_reported"]
    q2 = analyze.pair_arrays(dual, direct, "U", "V")
    ok &= np.allclose(q2["d_F"][0], -q["d_F"][0], equal_nan=True) and np.allclose(q2["d_F"][1], -q["d_F"][1], equal_nan=True)
    wv = analyze.pair_rows(dual, direct, "W", "V", analyze.pair_arrays(dual, direct, "W", "V"))[k]
    ok &= np.isclose(wv["d_F"], analyze.g(direct["W"].F[k]) - analyze.g(V.F[k])) and abs(wv["d_F"] / wv["d_F_se"]) < 4
    report("contrasts on synthetic data with F_A = F_U^0.75", bool(ok), f"t = 48: d_F {r['d_F']:.4f} ± {r['d_F_se']:.4f} vs ln 0.75 = {np.log(0.75):.4f}; D {r['D']:.4f}; R {r['R']:.3f} ± {r['R_se']:.3f}; "
                                                                    f"d_S {r['d_S']:.4f} vs {dS:.4f}; z = " + ", ".join(f"{v:.2f}" for v in z) + "; reversed pair changes the sign; resample 7 of F and mean T by hand")
    m = analyze.pair_rows(dual, direct, "Vp", "V", analyze.pair_arrays(dual, direct, "Vp", "V"))[k]
    ok = (not m["R_reported"]) and np.isnan(m["R"]) and np.isnan(m["R_se_delta"]) and np.isfinite(m["d_F"]) and m["d_H"] == 0
    ok &= np.isclose(analyze.ratio_se_delta(0.0, 0.02, 0.1, 0.001), 0.2) and np.isnan(analyze.ratio_se_delta(0.1, 0.02, 0.0, 0.001))
    report("R = d_F/d_H", bool(ok), f"not given for the mirror image (d_F {m['d_F']:.4f}, d_H {m['d_H']:.1f}); delta error finite for d_F = 0 (0.2) and absent for d_H = 0")

    # validity: nothing is computed from an incomplete set of resamples
    s = analyze.stat(1.0, np.r_[np.ones(1999), np.nan])
    t = analyze.stat(1.0, np.r_[np.zeros(1000), np.ones(1000)])
    b = np.array([[1.5, -2.0], [0.0, -3.5], [1.0, -3.0], [1.25, -3.25]])
    full = analyze.band([("a", 1.0, b[:, 0]), ("b", -3.0, b[:, 1])])
    spread = np.abs(b - [1.0, -3.0]).max(1)
    gap = analyze.band([("a", 1.0, b[:, 0]), ("b", -3.0, np.r_[np.nan, b[1:, 1]])])
    hole = analyze.band([("a", np.nan, b[:, 0]), ("b", -3.0, b[:, 1])])
    ok = np.isnan(s[1]) and np.isnan(s[2]) and s[4] == 1999 and np.isclose(t[1], np.std(np.r_[np.zeros(1000), np.ones(1000)], ddof=1)) and t[4] == 2000
    ok &= full["largest"] == 3.0 and full["at"] == "b" and np.isclose(full["q95"], np.quantile(spread, 0.95)) and full["largest_lo"] == max(0, 3 - full["q95"])
    ok &= np.isnan(gap["q95"]) and gap["complete_resamples"] == 3 and np.isnan(hole["largest"]) and hole["cells_defined"] == 1
    ok &= np.isnan(analyze.g(np.array([0.0, 1.0]))).all() and np.isclose(analyze.g(np.array([0.5]))[0], np.log(np.log(2)))
    ok &= float(np.quantile([1.0, 3.0], 0.5, method="inverted_cdf")) == 1.0
    report("undefined values", bool(ok), f"one undefined resample: no error, 1999 valid; simultaneous band by hand q = {full['q95']:.4f}, not computed with a missing cell or resample; g(0), g(1) undefined")

    saved = design.coords_hash
    try:
        design.coords_hash = lambda name, L=640: 1
        try:
            analyze.check_direct(folder, dual, "smoke")
            rejected = False
        except ValueError as e:
            rejected = "site hash" in str(e)
    finally:
        design.coords_hash = saved
    report("direct output of other sites is rejected", rejected, "check_direct raises when the site hash is not that of the coordinate file")


def test_transfer():
    tr = analyze.Transfer(np.array([1.0, 3.0]), 2, np.array([2.0]))
    a = tr.shift(np.ones(2), np.array([[np.log(2)]]), detail=True)[0]
    tr2 = analyze.Transfer(np.array([1.0, 3.0]), 2, np.array([1.5, 2.5]))
    b = tr2.shift(np.ones(2), np.array([[0.0, np.log(2)]]), detail=True)[0]
    # a raw curve that rises between the knots: trapezoid on the coarse grid, and the same on a fine grid against the exact integral
    c = tr2.shift(np.ones(2), np.array([[np.log(2), 0.0]]))[0]
    fine = analyze.Transfer(np.array([1.0, 3.0]), 2, np.array([1.5, 2.5]), np.arange(0, 3, 1e-4)).shift(np.ones(2), np.array([[np.log(2), 0.0]]))[0]
    # r = 2 for any sample: integral = mean T - sum (p_i^2 - p_(i-1)^2) T_(i), also with unequal batch weights
    T = np.random.default_rng(3).exponential(size=100000)
    big = analyze.Transfer(T, 100, analyze.TIMES.astype(float))
    w = analyze.weights(2, 100)[0]
    order = np.argsort(T, kind="stable")
    exact = []
    for weight in (np.ones(100), w):
        p = np.cumsum(weight[(np.arange(len(T)) % 100)[order]])
        p = np.r_[0, p / p[-1]]
        exact.append(np.sum(np.diff(p) * T[order]) - np.sum(np.diff(p**2) * T[order]))
    got = [big.shift(np.ones(100), np.full((1, 24), np.log(2)))[0], big.shift(w, np.full((1, 24), np.log(2)))[0]]
    one = big.shift(w, np.zeros((1, 24)))[0]
    missing = big.shift(w, np.r_[np.nan, np.zeros(23)][None])[0]
    same = np.array_equal(analyze.weights(3, 100), analyze.weights(3, 100)) and not np.array_equal(analyze.weights(3, 100), analyze.weights(4, 100))
    ok = abs(a[0] + 0.5) < 1e-12 and abs(b[0]) < 1e-12 and abs(b[2] - 0.25) < 1e-12 and b[1] < 0 and abs(c + 0.25) < 1e-12 and abs(fine + 0.2498863244) < 1e-6
    ok &= np.allclose(got, exact, rtol=0, atol=1e-9) and abs(one) < 1e-9 and np.isnan(missing) and same
    ok &= analyze.weights(0, 100).shape == (2000, 100) and bool((analyze.weights(0, 100).sum(1) == 100).all())
    report("transfer of the distribution of U", bool(ok), f"two runs: {a[0]:.6f} (exact -0.5); running maximum removes a drop of {b[2]:.2f}; rising curve: trapezoid {c:.4f}, fine grid {fine:.7f} "
                                                         f"(exact -0.2498863); r = 2 on 100000 runs: {got[0]:.9f} vs {exact[0]:.9f}, weighted {got[1]:.9f} vs {exact[1]:.9f}; "
                                                         f"undefined r gives no value; resampling weights reproducible: {same}")


def seeds_in(x, found):
    if isinstance(x, dict):
        for k, v in x.items():
            if k == "seed" and isinstance(v, (int, float, str)) and str(v).lstrip("-").isdigit():
                found.add(int(v))
            else:
                seeds_in(v, found)
    elif isinstance(x, list):
        for v in x:
            seeds_in(v, found)


def splitmix(x):
    x = (x + 0x9E3779B97F4A7C15) & M
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M
    return z ^ (z >> 31)


def test_seeds():
    """The seeds of the stages are used by no other simulator call of the repository, and all random streams of the stages differ.
    Run i of a seed is initialised from splitmix(seed) ^ (i * constant), in shapes and in contact_process alike."""
    found = set()
    for folder in ("ancestor_clusters", "calibrated_equal", "timing_scope"):
        for a in pd.read_csv(ROOT / "data" / folder / "cells.csv", keep_default_na=False).arguments:
            seeds_in(json.loads(a), found)
    seeds_in(json.loads((ROOT / "config" / "experiments.json").read_text()), found)
    main, smoke = design.seeds("main"), design.seeds("smoke")
    new = set(main) | set(smoke)
    with np.errstate(over="ignore"):
        keys = np.concatenate([np.uint64(splitmix(seed)) ^ (np.arange(runs, dtype=np.uint64) * np.uint64(0xD1342543DE82EF95)) for seed, runs in {**main, **smoke}.items()])
    distinct = len(np.unique(keys)) == len(keys)
    report("seeds", len(new) == 16 and not (new & found) and distinct and len(found) > 1000,
           f"{len(found)} seeds of the other simulator calls; main {sorted(main)[0]}, {sorted(main)[1]}-{sorted(main)[-1]}, smoke {sorted(smoke)[0]}, "
           f"{sorted(smoke)[1]}-{sorted(smoke)[-1]}: {len(new & found)} in common; {len(keys)} random streams all distinct: {distinct}")


def test_listed_calls():
    """data/equal_perimeter/cells.csv lists the calls of the stage main as design.py defines them."""
    d = pd.read_csv(design.CELLS, keep_default_na=False).set_index("cell")
    listed = design.listed("main")
    ok = list(d.index) == list(listed) and all(json.loads(d.arguments[c]) == a for c, a in listed.items()) and d.sha256.str.fullmatch("[0-9a-f]{64}").all()
    report("listed calls", bool(ok), f"{len(d)} calls with the arguments of design.py and a SHA-256 each")


if __name__ == "__main__":
    sys.exit(run([test_geometry, test_overlap, test_rejects, test_same_as_contact_process, test_dt, test_threads, test_estimators, test_transfer, test_seeds, test_listed_calls]))

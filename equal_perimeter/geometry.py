"""python equal_perimeter/geometry.py [FOLDER]   -> FOLDER/<name>.txt (one "x y" per line) and FOLDER/geometry.json
(default FOLDER: the folder coords/ of the output folder, see design.py)

The seven starts of 256 sites on the 640 x 640 torus (Sec. IV D, Appendix D, Table VII): five combs C(g1,g2,g3), the mirror image of
one of them, and a 16 x 16 square. A comb has a base x = 0..31, y = 0,1 and four teeth of width 2 and height 24 that begin at
x = 0, 2+g1, 4+g1+g2, 30, so that g1, g2, g3 are the gaps between the teeth. Names: U = C(8,8,8), C6 = C(6,6,12), C4 = C(4,4,16),
V = C(2,2,20), W = C(2,20,2), Vp = C(20,2,2) (the mirror image of V), S the square.

The combs share the number of sites k, the perimeter P (pairs of an active and an inactive neighbor), the bounding rectangle, and the
numbers of active and of inactive sites with a given number of active neighbors. The mean number of active sites n(t) then has the
same first two derivatives at t = 0. checked() asserts all this from the coordinates."""
import json
import sys
from collections import deque
from pathlib import Path

L = 640
LAMBDA = 0.85 * 1.64877
ORDER = ("U", "C6", "C4", "V", "W", "S", "Vp")  # order of the seeds of the starts and of the columns of the dual output
GAPS = dict(U=(8, 8, 8), C6=(6, 6, 12), C4=(4, 4, 16), V=(2, 2, 20), W=(2, 20, 2), Vp=(20, 2, 2))
LABEL = dict(U="comb, gaps 8, 8, 8", C6="comb, gaps 6, 6, 12", C4="comb, gaps 4, 4, 16", V="comb, gaps 2, 2, 20", W="comb, gaps 2, 20, 2", S="square, 16 x 16",
             Vp="comb, gaps 20, 2, 2 (mirror image of V)")
STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1))
SECOND = [(0, 0), (3, 0), (9, 4)]  # a set K whose overlap number differs between all seven starts


def comb(g1, g2, g3):
    assert 6 + g1 + g2 + g3 == 30
    sites = [(x, y) for x in range(32) for y in range(2)]
    for x0 in (0, 2 + g1, 4 + g1 + g2, 30):
        sites += [(x, y) for x in (x0, x0 + 1) for y in range(2, 26)]
    return sites


def square(n=16):
    return [(x, y) for x in range(n) for y in range(n)]


def centred(sites, L=L):
    w = max(x for x, _ in sites) + 1
    h = max(y for _, y in sites) + 1
    return [(x + (L - w) // 2, y + (L - h) // 2) for x, y in sites]


def starts():
    d = {name: comb(*g) for name, g in GAPS.items()}
    d["S"] = square()
    return {name: d[name] for name in ORDER}


def degrees(A, L):
    """Number of active neighbours of every active site and of every inactive site that has one (torus, four directions)."""
    inside, outside = {}, {}
    for x, y in A:
        for dx, dy in STEPS:
            v = ((x + dx) % L, (y + dy) % L)
            if v in A:
                inside[(x, y)] = inside.get((x, y), 0) + 1
            else:
                outside[v] = outside.get(v, 0) + 1
    for v in A:
        inside.setdefault(v, 0)
    return inside, outside


def kPQ(A, L):
    inside, outside = degrees(A, L)
    return len(A), sum(outside.values()), sum(d * d for d in outside.values())


def components(A, L):
    seen, count = set(), 0
    for s in A:
        if s in seen:
            continue
        count += 1
        seen.add(s)
        queue = deque([s])
        while queue:
            x, y = queue.popleft()
            for dx, dy in STEPS:
                v = ((x + dx) % L, (y + dy) % L)
                if v in A and v not in seen:
                    seen.add(v)
                    queue.append(v)
    return count


def second(k, P, Q, c):
    """n'(0) and n''(0) of the mean number of active sites: G k = -k + c P, G P = 4k - 2P + c (4P - 2Q), n'' = -G k + c G P."""
    first = -k + c * P
    return first, -first + c * (4 * k - 2 * P + c * (4 * P - 2 * Q))


def third(A, L, c):
    """n'''(0): the generator applied to n'' by listing every state one event away (recovery rate 1, activation rate c d)."""
    inside, outside = degrees(A, L)
    base = second(*kPQ(A, L), c)[1]
    total = 0.0
    for v in A:
        total += second(*kPQ(A - {v}, L), c)[1] - base
    for v, d in outside.items():
        total += c * d * (second(*kPQ(A | {v}, L), c)[1] - base)
    return total


def overlap(A, K, L):
    """|A - K| on the torus = number of translations r with (A + r) meeting K."""
    return len({((ax - zx) % L, (ay - zy) % L) for ax, ay in A for zx, zy in K})


def describe(sites, L=L, lam=LAMBDA):
    A = {(x % L, y % L) for x, y in sites}
    assert len(A) == len(sites), "duplicate sites"
    inside, outside = degrees(A, L)
    k, P, Q = kPQ(A, L)
    assert P == 4 * k - sum(inside.values())
    xs, ys = [x for x, _ in sites], [y for _, y in sites]
    first, sec = second(k, P, Q, lam / 4)
    return dict(k=k, P=P, Q=Q, components=components(A, L), box=[max(xs) - min(xs) + 1, max(ys) - min(ys) + 1],
                active=[sum(d == i for d in inside.values()) for i in range(5)],
                inactive=[L * L - k - len(outside)] + [sum(d == i for d in outside.values()) for i in range(1, 5)],
                n1=first, n2=sec, n3=third(A, L, lam / 4))


def images(sites):
    """The eight images of a set under the symmetries of the square, each moved to the origin."""
    out = []
    for flip in (False, True):
        s = [(-x, y) if flip else (x, y) for x, y in sites]
        for _ in range(4):
            s = [(-y, x) for x, y in s]
            mx, my = min(x for x, _ in s), min(y for _, y in s)
            out.append(tuple(sorted((x - mx, y - my) for x, y in s)))
    return out


def checked():
    """Coordinates (centred) and descriptions of the seven starts, after the asserts of what they share."""
    raw = starts()
    info = {name: describe(centred(s)) for name, s in raw.items()}
    combs = [n for n in ORDER if n != "S"]
    for n in combs:
        d = info[n]
        assert (d["k"], d["P"], d["Q"], d["components"], d["box"]) == (256, 260, 272, 1, [32, 26]), (n, d)
        assert d["active"] == [0, 0, 10, 240, 6] and d["inactive"] == [L * L - 256 - 254, 248, 6, 0, 0], (n, d)
        assert abs(d["n1"] + 164.9054575) < 1e-7 and abs(d["n2"] - 402.37504068) < 1e-7, (n, d)
    s = info["S"]
    assert (s["k"], s["P"], s["Q"], s["components"], s["box"]) == (256, 64, 64, 1, [16, 16])
    assert s["active"] == [0, 0, 4, 56, 196] and s["inactive"] == [L * L - 256 - 64, 64, 0, 0, 0]
    assert abs(s["n1"] + 233.576728) < 1e-6 and abs(s["n2"] - 563.21513372) < 1e-7
    # the third derivative is shared by U, C6, C4 and by V, W, Vp, and differs between the two groups
    for n in ("U", "C6", "C4"):
        assert abs(info[n]["n3"] + 1398.266) < 2e-3, (n, info[n]["n3"])
    for n in ("V", "W", "Vp"):
        assert abs(info[n]["n3"] + 1414.781) < 2e-3, (n, info[n]["n3"])
    # Vp is the left-right mirror image of V; no other two starts are images of each other
    assert {(31 - x, y) for x, y in raw["V"]} == set(raw["Vp"])
    shape = {n: tuple(sorted(raw[n])) for n in ORDER}
    for i, a in enumerate(ORDER):
        for b in ORDER[i + 1:]:
            assert (shape[b] in images(raw[a])) == ({a, b} == {"V", "Vp"}), (a, b)
    # overlap with two small sets, on the plane (the torus is far larger than the sets)
    two, three = [(0, 0), (3, 0)], [(0, 0), (1, 0), (0, 1)]
    X3 = {n: overlap(set(raw[n]), two, L) for n in ORDER}
    assert X3 == dict(U=454, C6=454, C4=454, V=406, W=406, S=304, Vp=406), X3
    assert overlap(set(raw["U"]), three, L) == 386
    assert overlap(set(raw["U"]), [(-x, -y) for x, y in three], L) == 383  # |U + K|
    # a second set, which tells all seven starts apart
    X7 = {n: overlap(set(raw[n]), SECOND, L) for n in ORDER}
    assert X7 == dict(U=638, C6=658, C4=618, V=634, W=654, S=440, Vp=630), X7
    for n in ORDER:
        info[n]["X_two"], info[n]["X_second"] = X3[n], X7[n]
    return {n: centred(s) for n, s in raw.items()}, info


def write(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    coords, info = checked()
    for n in ORDER:
        (folder / f"{n}.txt").write_text("".join(f"{x} {y}\n" for x, y in coords[n]))
    (folder / "geometry.json").write_text(json.dumps(dict(L=L, lam=LAMBDA, order=ORDER, starts=info), indent=1) + "\n")
    return info


if __name__ == "__main__":
    if len(sys.argv) > 1:
        out = sys.argv[1]
    else:
        import design
        out = design.COORDS
    for n, d in write(out).items():
        print(f"{n:3s} k={d['k']} P={d['P']} Q={d['Q']} comp={d['components']} box={d['box'][0]}x{d['box'][1]} active(2,3,4)={d['active'][2:]} "
              f"inactive(1,2)={d['inactive'][1:3]} n'={d['n1']:.6f} n''={d['n2']:.6f} n'''={d['n3']:.3f} X(3,0)={d['X_two']} X(second)={d['X_second']}")

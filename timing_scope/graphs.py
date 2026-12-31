"""python timing_scope/graphs.py   -> timing_scope/graphs/<type>.bin and <type>.json for the four graph types of group N (fixed seeds).
Every graph is undirected, simple, connected and 8-regular on L*L vertices. File: int32 {40508, n, 8, G}, then G*n*8 neighbors.
torus   the eight-neighbor torus, one graph, neighbor order as in the simulator
rew1    1% of the edges replaced by degree-preserving exchanges of two edges, 20 realizations
rew10   10%, 20 realizations
rrg     random 8-regular graph (random pairing of half-edges, then exchanges that remove loops and multiple edges), 20 realizations"""

import hashlib, json, os, sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

MAGIC = 40508
SEED = 5900000000
TYPES = ("torus", "rew1", "rew10", "rrg")
SHARE = dict(rew1=0.01, rew10=0.1)


def need(ok, *why):
    if not ok:
        raise ValueError(" ".join(map(str, why)))


def torus(L):
    v = np.arange(L * L)
    x, y = (v // L, v % L)
    return np.stack([(x + a) % L * L + (y + b) % L for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b], 1).astype(np.int32)


def edges(nb):
    """Undirected edges (v<w) of neighbor lists."""
    v = np.repeat(np.arange(len(nb)), 8)
    w = nb.reshape(-1)
    m = v < w
    return np.stack([v[m], w[m]], 1)


def key(a, b):
    return (a, b) if a < b else (b, a)


def neighbor_lists(n, E):
    """Neighbor lists of an 8-regular edge list; the neighbors of each vertex are in increasing order."""
    E = np.asarray(E)
    a = np.r_[E[:, 0], E[:, 1]]
    b = np.r_[E[:, 1], E[:, 0]]
    need((np.bincount(a, minlength=n) == 8).all(), "degree")
    return b[np.lexsort((b, a))].reshape(n, 8).astype(np.int32)


def rewire(L, p, rng):
    """Exchange pairs (a,b),(u,v) -> (a,v),(u,b) of edges that are still original, chosen uniformly, until exactly round(p*E/2)*2 original
    edges are gone. A new edge may be neither a loop, nor present, nor an edge of the torus, so the changed share is exact."""
    nb = torus(L)
    if p == 0:
        return nb
    E = [tuple(e) for e in edges(nb).tolist()]
    orig = set(E)
    now = set(E)
    pool = list(range(len(E)))
    swaps = int(round(p * len(E) / 2))
    done = tries = 0
    while done < swaps:
        tries += 1
        need(tries < 100 * swaps + 1000, "rewiring does not finish")
        i, j = rng.choice(len(pool), 2, replace=False) if len(pool) < 1000 else rng.integers(len(pool), size=2)
        if i == j:
            continue
        ((a, b), (u, v)) = (E[pool[i]], E[pool[j]])
        if rng.integers(2):
            u, v = (v, u)
        if a == v or u == b:
            continue
        e, f = (key(a, v), key(u, b))
        if e == f or e in now or f in now or (e in orig) or (f in orig):
            continue
        now -= {E[pool[i]], E[pool[j]]}
        now |= {e, f}
        (E[pool[i]], E[pool[j]]) = (e, f)
        for q in sorted((i, j), reverse=True):
            pool[q] = pool[-1]
            pool.pop()
        done += 1
    return neighbor_lists(L * L, E)


def regular(n, rng):
    """Random pairing of the 8n half-edges; loops and multiple edges are removed by exchanges with uniformly chosen edges."""
    s = np.repeat(np.arange(n), 8)
    rng.shuffle(s)
    E = [key(int(a), int(b)) for (a, b) in s.reshape(-1, 2)]
    count = {}
    for e in E:
        count[e] = count.get(e, 0) + 1
    bad = [i for (i, e) in enumerate(E) if e[0] == e[1] or count[e] > 1]
    tries = 0
    while bad:
        i = bad.pop()
        a, b = E[i]
        while a == b or count[E[i]] > 1:
            tries += 1
            need(tries < 10**6, "repair does not finish")
            j = int(rng.integers(len(E)))
            u, v = E[j]
            if j == i:
                continue
            if rng.integers(2):
                u, v = (v, u)
            e, f = (key(a, v), key(u, b))
            if a == v or u == b or e == f or count.get(e, 0) or count.get(f, 0):
                continue
            for g in (E[i], E[j]):
                count[g] -= 1
            (E[i], E[j]) = (e, f)
            count[e] = count[f] = 1
            a, b = E[i]
    return neighbor_lists(n, E)


def check(nb):
    """Raise unless nb is a simple, undirected, connected 8-regular graph; return descriptive numbers."""
    n = len(nb)
    need(nb.shape == (n, 8) and nb.min() >= 0 and (nb.max() < n), "shape")
    v = np.repeat(np.arange(n), 8)
    w = nb.reshape(-1)
    need((v != w).all(), "loop")
    A = csr_matrix((np.ones(8 * n, int), (v, w)), (n, n))
    need(A.data.max() == 1 and A.nnz == 8 * n, "multiple edge")
    need((A != A.T).nnz == 0, "not symmetric")
    need((np.asarray(A.sum(0)).ravel() == 8).all() and (np.asarray(A.sum(1)).ravel() == 8).all(), "degree")
    need(connected_components(A, directed=False)[0] == 1, "not connected")
    tri = int((A @ A).multiply(A).sum()) // 6
    return dict(vertices=n, edges=4 * n, triangles=tri, clustering=6 * tri / (n * 56))


def overlap(nb, L):
    """Share of torus edges that are absent."""
    f = lambda x: set(map(tuple, edges(x).tolist()))
    t = f(torus(L))
    return len(t - f(nb)) / len(t)


def make(kind, L, real, seed=SEED):
    for attempt in range(20):
        rng = np.random.Generator(np.random.PCG64([seed, TYPES.index(kind), L, real, attempt]))
        nb = torus(L) if kind == "torus" else regular(L * L, rng) if kind == "rrg" else rewire(L, SHARE[kind], rng)
        try:
            return (nb, dict(check(nb), realization=real, attempt=attempt, changed=overlap(nb, L)))
        except ValueError as e:
            if "not connected" not in str(e):
                raise
    raise ValueError(f"no connected graph {kind} {real}")


def save(f, G):
    G = np.asarray(G, np.int32)
    need(G.ndim == 3 and G.shape[2] == 8, "graph stack")
    t = Path(str(f) + ".tmp")
    with open(t, "wb") as h:
        np.array([MAGIC, G.shape[1], 8, len(G)], np.int32).tofile(h)
        G.tofile(h)
    os.replace(t, f)


def load(f):
    x = np.fromfile(f, np.int32)
    need(x[0] == MAGIC and len(x) == 4 + x[1] * x[2] * x[3], "graph file")
    return x[4:].reshape(x[3], x[1], 8)


def build(folder, L=160, realizations=20):
    """Build a graph set if its JSON record is missing; otherwise require the binary file and check its hash, the lattice size and the number of
    realizations."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for kind in TYPES:
        f, m = (folder / f"{kind}.bin", folder / f"{kind}.json")
        sha = lambda: hashlib.sha256(f.read_bytes()).hexdigest()
        if m.exists():
            d = json.load(open(m))
            need(
                f.exists() and d["sha256"] == sha() and (d["L"] == L) and (len(d["graphs"]) == (1 if kind == "torus" else realizations)),
                "altered graph file",
                f,
            )
            continue
        out = [make(kind, L, r) for r in range(1 if kind == "torus" else realizations)]
        save(f, [x for (x, _) in out])
        t = str(m) + ".tmp"
        json.dump(dict(kind=kind, L=L, seed=SEED, sha256=sha(), graphs=[d for (_, d) in out]), open(t, "w"), indent=1)
        os.replace(t, m)
        print(
            kind, "triangles", np.mean([d["triangles"] for (_, d) in out]), "changed", np.mean([d["changed"] for (_, d) in out]), flush=True
        )


if __name__ == "__main__":
    build(Path(__file__).resolve().parent / "graphs")

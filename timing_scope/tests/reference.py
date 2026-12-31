"""Independent Python reference of the simulator mode trajectory with fixed=1: sets instead of arrays, every site as an origin, contamination decided by a function of the departure number.
Slow; for small graphs only."""

M64 = (1 << 64) - 1


def mix(x):
    """One step of splitmix64: (new state, output)."""
    x = x + 11400714819323198485 & M64
    z = x
    z = (z ^ z >> 30) * 13787848793156543929 & M64
    z = (z ^ z >> 27) * 10723151780598845931 & M64
    return (x, z ^ z >> 31)


class Stream:

    def __init__(self, seed, run):
        _, h = mix(seed & M64)
        h ^= run * 15074714826142052245 & M64
        h, self.a = mix(h)
        h, self.b = mix(h)

    def word(self):
        x, y = (self.a, self.b)
        self.a = y
        x ^= x << 23 & M64
        self.b = x ^ y ^ x >> 17 ^ y >> 26
        return self.b + y & M64

    def uniform(self):
        return (self.word() >> 11) * 2.0 ** (-53)

    def below(self, k):
        return self.word() * k >> 64


def torus(L):
    return [[(v // L + x) % L * L + (v % L + y) % L for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y] for v in range(L * L)]


def random_sites(n, k, r):
    s = []
    while len(s) < k:
        v = r.below(n)
        if v not in s:
            s.append(v)
    return s


def clusters(nb, k, M, r):
    """Centers without replacement; the clusters then add one site each in turn, each in breadth-first order with shuffled neighbors."""
    centers = random_sites(len(nb), M, r)
    taken = list(centers)

    def growth(c):
        queue = [c]
        for v in queue:
            order = list(range(8))
            for a in range(7, 0, -1):
                j = r.below(a + 1)
                (order[a], order[j]) = (order[j], order[a])
            for j in order:
                w = nb[v][j]
                if w not in taken:
                    taken.append(w)
                    queue.append(w)
                    yield w

    g = [growth(c) for c in centers]
    for _ in range(k // M - 1):
        for x in g:
            next(x)
    return taken


def contaminated_after(rule, j, before, memory, r):
    """State after the j-th active departure (j=1,2,...). memory: what COIN-permanent and FADE decided earlier."""
    q, c, f, h, perm, _ = rule
    if h:
        if j == 1:
            return True
        if perm:
            if "coin" not in memory:
                memory["coin"] = r.uniform() < h
            return memory["coin"]
        return r.uniform() < h
    if f:
        if j == 1:
            return True
        if memory.get("cleared"):
            return False
        if r.uniform() < f:
            memory["cleared"] = True
            return False
        return True
    if not before:
        return True
    return q == 0


def run(nb, start, rules, switch, ell, gamma, key, cap):
    """rules=(first,second); steps 0..switch-1 use the first. Returns T and per-step (n,u,arrivals,successes,sites reached)."""
    n = len(nb)
    active = set(start)
    rows = []
    t = 0
    while active and t < cap:
        rule = rules[0] if t < switch else rules[1]
        c, beta = (rule[1], rule[5])
        new = set()
        got = set()
        arr = succ = 0
        for o in range(n):
            r = Stream(key, 2 * t * n + o)
            w = r.word()
            path = [o]
            for _ in range(ell):
                path.append(nb[path[-1]][w & 7])
                w >>= 3
            j = 0
            s = False
            memory = {}
            for a, b in zip(path, path[1:]):
                if a in active:
                    j += 1
                    s = contaminated_after(rule, j, s, memory, r)
                if s and c and (r.uniform() < c):
                    s = False
                if s:
                    hit = r.uniform() < beta
                    if b not in active:
                        arr += 1
                        got.add(b)
                        if hit:
                            succ += 1
                            new.add(b)
        rows.append((len(active), len(new), arr, succ, len(got)))
        active = {v for v in active | new if Stream(key, (2 * t + 1) * n + v).uniform() >= gamma}
        t += 1
    if active:
        rows.append((len(active), 0, 0, 0, 0))
    return (cap + 1 if active else t, rows)


def cell(nbs, k, M, runs, batches, seed, ell, gamma, rules, switch, cap=10**6):
    """nbs: list of neighbor lists. Returns T[run][arm] and sums[batch][arm][t]=[n,alive,u,arrivals,successes,sites reached]."""
    T = [[0, 0] for _ in range(runs)]
    sums = [[{}, {}] for _ in range(batches)]
    _, base = mix(seed ^ 6616326156522464677)
    for i in range(2 * runs):
        run_, arm = divmod(i, 2)
        b = run_ % batches
        nb = nbs[b % len(nbs)]
        r = Stream(seed, i)
        start = random_sites(len(nb), k, r) if arm else clusters(nb, k, M, r)
        (T[run_][arm], rows) = run(nb, start, rules, switch, ell, gamma, base ^ i * 11400714819323198485 & M64 | 1, cap)
        for t, (n, u, a, s, g) in enumerate(rows):
            x = sums[b][arm].setdefault(t, [0] * 6)
            for j, v in enumerate((n, 1, u, a, s, g)):
                x[j] += v
    return (T, sums)

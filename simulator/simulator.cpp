// Contagion carried by packets on an eight-neighbor torus, or on any 8-regular graph read from a file.
//
// One step: every site launches a packet that walks ell hops. A packet that leaves an active site makes an active
// departure, which sets its contamination by the rule below. A contaminated packet that hops onto an inactive site makes
// it adopt with probability beta. After all walks the adopting sites join the active set, and every active site, old or
// new, recovers with probability gamma. The extinction time T is the first step with no active site.
//
// Usage: simulator MODE key=value ...
//   rule=q,c,f,h,perm,beta
//        OR     0,0,0,0,0     contaminated after the first active departure
//        XOR    1,0,0,0,0     toggled at every active departure
//        COIN   0,0,0,h,0     redrawn at every active departure after the first: contaminated with probability h
//        COINP  0,0,0,h,1     redrawn once, at the second active departure, and then kept
//        FADE   0,0,f,0,0     cleaned permanently with probability f at every active departure after the first
//        LOSS   0,c,0,0,0     cleaned with probability c before every hop; a later active departure contaminates again
//        At most one of q, c, f, h is nonzero; q and perm are 0 or 1; c < 1; perm=1 needs h > 0. With q, c, f, h all zero the rule is OR,
//        so COIN with h=0 must be given as FADE with f=1 (0,0,1,0,0).
//   ell, gamma, L, seed, runs in every mode; k = number of initially active sites; steps = largest number of steps
//
//   extinction  k steps         CSV run,arm,T. Arm C: one compact cluster; arm R: uniformly random sites. T = steps+1 if still active.
//   decay       steps           CSV run,t,n,r2. n active sites at the steps 8, 11, 16, 23, ... (8*2^(i/2), rounded) from a fully active torus.
//   spreading   steps           the same from one active site; r2 = summed squared distance from it.
//   arrivals    k               CSV run,j,n. Arrivals at inactive sites after j active departures, one step, state fixed;
//                               even runs start clustered, odd runs random. k=0: state reached after `steps` steps from a full torus.
//   snapshot    k steps         CSV arm,t,v. Active sites at every step of run pair `runs` (counted from 0) of mode extinction.
//   one_step    k               CSV v,start,count. How often each site is active after one step from a fixed start (for tests).
//   weights     k M             CSV j,packets,contaminated. Contamination just after the j-th active departure; the last row (j=-1)
//                               counts packets with at least three departures and those contaminated after the second and the third.
//                               Only the rules at active departures are applied; the cleaning of LOSS before a hop is ignored, so the
//                               mode does not describe LOSS.
//   trajectory  k M batches cap [switch rule2] [graph] [arms=2] [series=1] [fixed=0] [origins=auto|full|rect] [tables=1] out
//                               start with M clusters of k/M sites (arm 0) and k random sites (arm 1); k = L*L is the fully active
//                               start; binary output, see trajectory(). graph: file of 8-regular graphs, accepted by this mode only.
//   dual        batches cap times [shapes] out
//                               OR and LOSS only: the set of starting sites from which a given site would be active; binary output,
//                               see dual().
// Every (seed, run) pair has its own random stream, so the output does not depend on the number of threads (OMP_NUM_THREADS).

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <string>
#include <vector>
#include <omp.h>

using std::map;
using std::string;
using std::vector;
using u64 = uint64_t;

static double GAMMA = 0.4;
static int ELL = 6;

[[noreturn]] static void die(const string& message) {
    fprintf(stderr, "simulator: %s\n", message.c_str());
    fflush(stderr);
    _Exit(3);
}

static u64 splitmix(u64& x) {
    u64 z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// xorshift128+, seeded by hashing the pair (seed, run)
struct Rng {
    u64 a, b;
    Rng(u64 seed, u64 run) {
        u64 s = seed, h = splitmix(s) ^ (run * 0xd1342543de82ef95ULL);
        a = splitmix(h);
        b = splitmix(h);
    }
    u64 next() {
        u64 x = a, y = b;
        a = y;
        x ^= x << 23;
        b = x ^ y ^ (x >> 17) ^ (y >> 26);
        return b + y;
    }
    double uniform() { return (next() >> 11) * 0x1p-53; }
    int pick(int k) { return int((__uint128_t(next()) * k) >> 64); }
};

struct Rule {
    double q = 0, c = 0, f = 0, h = 0, beta = 0;
    bool perm = false;
};

enum Origins { AUTO, FULL, RECT };  // AUTO: squares on the torus, breadth-first search on other graphs; FULL: every site; RECT: squares (mode dual, tests)

struct Packet {
    bool contaminated = false, settled = false, departed = false;  // settled: later active departures change nothing
};

struct World {
    int L, n;
    Rule rule;
    vector<int> own;
    const int* nb;
    bool torus = true;
    int extra = 0;  // 1 in mode dual, where packets up to ell hops away matter
    Origins how = AUTO;
    vector<char> on, hit, mark;
    vector<int> active, origin, fresh, reached;
    long arrivals = 0, successes = 0;  // contaminated arrivals at inactive sites in the last step, and those that passed the adoption draw
    u64 key = 0, now = 0;              // key != 0: draws depend on (run, step, site) only, not on the order of processing (tests)

    explicit World(int L_) : L(L_), n(L_ * L_), own(size_t(n) * 8), on(n), hit(n), mark(n) {
        for (int v = 0; v < n; v++) {
            int k = 0;
            for (int x = -1; x <= 1; x++)
                for (int y = -1; y <= 1; y++)
                    if (x || y) own[v * 8 + k++] = (v / L + x + L) % L * L + (v % L + y + L) % L;
        }
        nb = own.data();
    }
    void use_graph(const int* g) {
        nb = g;
        torus = false;
    }
    void clear() {
        for (int v : active) on[v] = 0;
        active.clear();
    }
    void add(int v) {
        if (!on[v]) {
            on[v] = 1;
            active.push_back(v);
        }
    }

    void every_origin() {
        origin.resize(n);
        std::iota(origin.begin(), origin.end(), 0);
    }
    void origins_by_search() {
        origin.clear();
        for (int v : active) {
            mark[v] = 1;
            origin.push_back(v);
        }
        size_t lo = 0;
        bool most = false;
        for (int d = 1; d < ELL && !most; d++) {
            size_t hi = origin.size();
            for (size_t i = lo; i < hi; i++)
                for (int j = 0; j < 8; j++) {
                    int w = nb[origin[i] * 8 + j];
                    if (!mark[w]) {
                        mark[w] = 1;
                        origin.push_back(w);
                    }
                }
            lo = hi;
            most = origin.size() * 4 >= size_t(n) * 3;
        }
        for (int w : origin) mark[w] = 0;
        if (most) every_origin();
    }
    // Sites from which packets are launched. Forward steps skip packets that start more than ell-1 hops from every active site, which cannot
    // become contaminated in time; mode dual (extra = 1) keeps those up to ell hops away. Squares on the torus, breadth-first search on other
    // graphs; both fall back to every site when the selection would cover most of the lattice.
    void origins() {
        if (how == FULL) return every_origin();
        if (!torus && how == AUTO) return origins_by_search();
        const int E = ELL + extra, width = 2 * E - 1;
        if ((long)active.size() * width * width >= n || width > L) return every_origin();
        origin.clear();
        for (int v : active) {
            int vx = v / L, vy = v - vx * L;
            for (int x = 1 - E; x < E; x++) {
                int X = vx + x;
                X += X < 0 ? L : X >= L ? -L : 0;
                X *= L;
                for (int y = 1 - E; y < E; y++) {
                    int Y = vy + y;
                    Y += Y < 0 ? L : Y >= L ? -L : 0;
                    int w = X + Y;
                    if (!mark[w]) {
                        mark[w] = 1;
                        origin.push_back(w);
                    }
                }
            }
        }
        for (int w : origin) mark[w] = 0;
    }

    inline void depart(Packet& p, Rng& r) const {
        if (rule.h > 0 && p.departed) {
            p.contaminated = r.uniform() < rule.h;
            if (rule.perm) p.settled = true;
        } else if (!p.contaminated) {
            p.contaminated = true;
        } else if (rule.f > 0) {
            if (r.uniform() < rule.f) {
                p.contaminated = false;
                p.settled = true;
            }
        } else if (rule.q > 0) {
            p.contaminated = false;
        }
        p.departed = true;
    }

    size_t step(Rng& r) { return key ? advance<true>(r) : advance<false>(r); }
    template <bool FIXED>
    size_t advance(Rng& run) {
        origins();
        fresh.clear();
        reached.clear();
        arrivals = successes = 0;
        Rng local(0, 0);
        Rng& r = FIXED ? local : run;
        for (int v : origin) {
            if constexpr (FIXED) local = Rng(key, (now * 2) * n + v);
            Packet p;
            u64 walk = r.next();
            for (int j = 0; j < ELL; j++) {
                if (on[v] && !p.settled) depart(p, r);
                if (p.contaminated && rule.c > 0 && r.uniform() < rule.c) p.contaminated = false;
                v = nb[v * 8 + (walk & 7)];
                walk >>= 3;
                if (!p.contaminated) continue;
                bool adopts = r.uniform() < rule.beta;
                if (on[v]) continue;
                arrivals++;
                if (!hit[v]) {
                    hit[v] = 1;
                    reached.push_back(v);
                }
                if (adopts) {
                    successes++;
                    if (hit[v] == 1) {
                        hit[v] = 2;
                        fresh.push_back(v);
                    }
                }
            }
        }
        auto recovers = [&](int v) {
            if constexpr (FIXED) local = Rng(key, (now * 2 + 1) * n + v);
            return r.uniform() < GAMMA;
        };
        for (int v : reached) hit[v] = 0;
        size_t k = 0;
        for (int v : active) {
            if (recovers(v)) on[v] = 0;
            else active[k++] = v;
        }
        active.resize(k);
        for (int v : fresh)
            if (!recovers(v)) {
                on[v] = 1;
                active.push_back(v);
            }
        now++;
        return active.size();
    }

    // One step of all packets for mode dual. The walk of each packet is drawn forward and read backward; `transmits` holds while the site
    // reached backward would pass contamination to a site of the set through hops without cleaning. New sites are collected in fresh.
    void backward(Rng& r) {
        int path[22];
        for (int o : origin) {
            u64 walk = r.next();
            path[0] = o;
            bool any = false;
            for (int j = 0; j < ELL; j++) {
                path[j + 1] = nb[path[j] * 8 + (walk & 7)];
                walk >>= 3;
                any |= on[path[j + 1]];
            }
            if (!any) continue;
            bool transmits = false;
            for (int j = ELL; j >= 1; j--) {
                if (on[path[j]] && r.uniform() < rule.beta) transmits = true;             // adoption draw of hop j
                if (transmits && rule.c > 0 && r.uniform() < rule.c) transmits = false;  // cleaning before hop j
                int v = path[j - 1];
                if (transmits && !on[v] && !hit[v]) {
                    hit[v] = 1;
                    fresh.push_back(v);
                }
            }
        }
    }

    // One packet from every site, state fixed: packets with at least j active departures, and those contaminated just after the j-th
    void weights(Rng& r, long* packets, long* dirty, long* pair) const {
        for (int o = 0; o < n; o++) {
            int v = o, j = 0;
            Packet p;
            bool second = false;
            u64 walk = r.next();
            for (int i = 0; i < ELL; i++) {
                if (on[v]) {
                    if (!p.settled) depart(p, r);
                    j++;
                    packets[j]++;
                    dirty[j] += p.contaminated;
                    if (j == 2) second = p.contaminated;
                    if (j == 3) {
                        pair[0]++;
                        pair[1] += p.contaminated && second;
                    }
                }
                v = nb[v * 8 + (walk & 7)];
                walk >>= 3;
            }
        }
    }
    void count_arrivals(Rng& r, double* count) const {
        for (int v = 0; v < n; v++) {
            u64 walk = r.next();
            int j = 0, x = v;
            for (int hop = 0; hop < ELL; hop++) {
                j += on[x];
                x = nb[x * 8 + (walk & 7)];
                walk >>= 3;
                if (!on[x]) count[j]++;
            }
        }
    }

    void scatter(int k, Rng& r) {
        clear();
        while ((int)active.size() < k) add(r.pick(n));
    }
    // M clusters of k/M sites. Centers are uniform without replacement; the clusters then take turns, one site each, every
    // cluster growing breadth-first with shuffled neighbor order. M=1 is the compact cluster, M=k the random start.
    void clusters(int k, int M, Rng& r) {
        struct Growth {
            vector<int> queue;
            size_t next = 0;
            int a = 8, order[8];
        };
        if (M < 1 || k % M) die("k must be a multiple of the number of clusters");
        clear();
        vector<Growth> growth(M);
        for (auto& g : growth) {
            int v;
            do v = r.pick(n);
            while (on[v]);
            add(v);
            g.queue.push_back(v);
        }
        for (int size = 1; size < k / M; size++)
            for (auto& g : growth)
                for (;;) {
                    if (g.a == 8) {
                        if (g.next >= g.queue.size()) die("a cluster has no inactive neighbor left");
                        for (int a = 0; a < 8; a++) g.order[a] = a;
                        for (int a = 7; a; a--) std::swap(g.order[a], g.order[r.pick(a + 1)]);
                        g.next++;
                        g.a = 0;
                    }
                    int w = nb[g.queue[g.next - 1] * 8 + g.order[g.a++]];
                    if (!on[w]) {
                        add(w);
                        g.queue.push_back(w);
                        break;
                    }
                }
    }
    // Directed edges between active sites, and connected components of the active set
    void shape(long& inner, long& parts) {
        vector<int> stack;
        for (int v : active)
            for (int j = 0; j < 8; j++) inner += on[nb[v * 8 + j]];
        for (int a : active)
            if (!mark[a]) {
                parts++;
                mark[a] = 1;
                stack.push_back(a);
                while (!stack.empty()) {
                    int v = stack.back();
                    stack.pop_back();
                    for (int j = 0; j < 8; j++) {
                        int w = nb[v * 8 + j];
                        if (on[w] && !mark[w]) {
                            mark[w] = 1;
                            stack.push_back(w);
                        }
                    }
                }
            }
        for (int a : active) mark[a] = 0;
    }
};

struct Args {
    map<string, string> v;
    string text(const string& k, const string& d) const {
        auto i = v.find(k);
        return i == v.end() ? d : i->second;
    }
    double number(const string& k, double d) const {
        auto i = v.find(k);
        if (i == v.end()) return d;
        char* end;
        double x = strtod(i->second.c_str(), &end);
        if (i->second.empty() || *end || !std::isfinite(x)) die(k + " must be a finite number: " + i->second);
        return x;
    }
    long integer(const string& k, long d, long low, long high) const {
        auto i = v.find(k);
        long x = d;
        if (i != v.end()) {
            const string& s = i->second;
            char* end;
            errno = 0;
            x = strtol(s.c_str(), &end, 10);
            if (s.empty() || *end || errno || !(isdigit((unsigned char)s[0]) || s[0] == '-')) die(k + " must be an integer: " + s);
        }
        if (x < low || x > high) die(k + " must lie between " + std::to_string(low) + " and " + std::to_string(high));
        return x;
    }
    u64 seed() const {
        const string s = text("seed", "0");
        char* end;
        errno = 0;
        u64 x = strtoull(s.c_str(), &end, 10);
        if (s.empty() || *end || errno || !isdigit((unsigned char)s[0])) die("seed must be a nonnegative integer: " + s);
        return x;
    }
    bool has(const string& k) const { return v.count(k) > 0; }
};

static const long MAX_RUNS = 500000000, MAX_RUNS_DUAL = 2000000000, MAX_STEPS = 1000000000;
static int lattice_size(const Args& a) { return a.integer("L", 0, 7, 4096); }
static int initial_sites(const Args& a, int L, int least) { return a.integer("k", 0, least, (long)L * L - 1); }

static Rule parse_rule(const string& s) {
    Rule r;
    double perm = 0;
    int used = -1;
    if (sscanf(s.c_str(), "%lf,%lf,%lf,%lf,%lf,%lf%n", &r.q, &r.c, &r.f, &r.h, &perm, &r.beta, &used) != 6 || used != (int)s.size())
        die("rule must be q,c,f,h,perm,beta: " + s);
    r.perm = perm == 1;
    bool ok = (perm == 0 || perm == 1) && (r.q == 0 || r.q == 1);
    for (double x : {r.f, r.h, r.beta}) ok &= x >= 0 && x <= 1;
    ok &= r.c >= 0 && r.c < 1 && (r.q > 0) + (r.c > 0) + (r.f > 0) + (r.h > 0) <= 1 && !(r.perm && r.h <= 0);
    if (!ok) die("rule out of range: " + s);
    return r;
}

// Graph file: int32 magic 40508, n, degree 8, G; then G*n*8 neighbor indices
static vector<int> read_graphs(const string& name, int n, int& G) {
    FILE* h = fopen(name.c_str(), "rb");
    if (!h) die("cannot open " + name);
    int a[4];
    if (fread(a, 4, 4, h) != 4 || a[0] != 40508 || a[1] != n || a[2] != 8 || a[3] < 1) die("graph header " + name);
    G = a[3];
    vector<int> x(size_t(G) * n * 8);
    if (fread(x.data(), 4, x.size(), h) != x.size() || fgetc(h) != EOF) die("graph size " + name);
    fclose(h);
    for (int g = 0; g < G; g++) {
        const int* p = &x[size_t(g) * n * 8];
        for (int v = 0; v < n; v++)
            for (int j = 0; j < 8; j++) {
                int w = p[v * 8 + j];
                if (w < 0 || w >= n || w == v) die("graph entry");
                for (int i = 0; i < j; i++)
                    if (p[v * 8 + i] == w) die("multiple edge");
            }
        for (int v = 0; v < n; v++)
            for (int j = 0; j < 8; j++) {
                int w = p[v * 8 + j];
                if (std::find(p + w * 8, p + w * 8 + 8, v) == p + w * 8 + 8) die("graph not symmetric");
            }
    }
    return x;
}

// Run i of arm a uses the stream (seed, 2i+a), as in mode extinction. Steps 0..switch-1 use rule, later steps rule2.
// Batch = i % batches; graph = batch % G. arms=1 simulates the random start only.
// Output (int64 unless noted): 40511, batches, runs, arms, len, 6, G, cap; [batches][2][3] sums over the starts {runs, directed
// inner edges, components}; [batches][2][6][len] sums {n(t), runs with T>t, distinct new adoptions before recovery, contaminated
// arrivals at inactive sites, successful arrivals, distinct inactive sites reached}; then int32 [runs][2] arrays of T (cap+1 = still
// active), inner edges and components. tables=0 replaces these three arrays by int64 [batches][2][2], the sums of T and of T^2 per batch
// and start; a run that is still active at the cap is then an error. series=0: len is 0 and the sums of inner edges and components stay 0.
static int trajectory(const Args& a) {
    const int F = 6;
    const int L = lattice_size(a), k = a.integer("k", 0, 1, (long)L * L), M = a.integer("M", 1, 1, k), runs = a.integer("runs", 0, 1, MAX_RUNS),
              nb = a.integer("batches", 100, 1, runs), cap = a.integer("cap", 131072, 1, MAX_STEPS), arms = a.integer("arms", 2, 1, 2),
              series = a.integer("series", 1, 0, 1), fixed = a.integer("fixed", 0, 0, 1), tables = a.integer("tables", 1, 0, 1);
    const long change = a.integer("switch", -1, -1, MAX_STEPS);
    const u64 seed = a.seed();
    const string how = a.text("origins", "auto"), graph = a.text("graph", ""), out = a.text("out", "");
    if (runs % nb || out.empty() || (how != "auto" && how != "full" && how != "rect")) die("bad arguments");
    if (how == "rect" && !graph.empty()) die("origins=rect is only valid on the torus");
    const Rule first = parse_rule(a.text("rule", ""));
    if ((change >= 0) != a.has("rule2")) die("switch and rule2 go together");
    const Rule second = change >= 0 ? parse_rule(a.text("rule2", "")) : first;
    int G = 0;
    vector<int> neighbors;
    if (!graph.empty()) neighbors = read_graphs(graph, L * L, G);
    if (G > 1 && nb % G) die("batches must be a multiple of the number of graphs");
    vector<vector<long>> sums(nb * 2);
    vector<long> starts(nb * 6);
    vector<int> T(tables ? size_t(runs) * 2 : 0), inner(T.size()), parts(T.size());
    vector<long> moments(tables ? 0 : nb * 4);
    int longest = 0;
#pragma omp parallel
    {
        World w(L);
        w.how = how == "full" ? FULL : how == "rect" ? RECT : AUTO;
        vector<vector<long>> P(nb * 2);
        vector<long> J(nb * 6), sum(moments.size());
        int last = 0;
#pragma omp for schedule(dynamic, 4)
        for (long i = 0; i < 2L * runs; i++) {
            int arm = i & 1;
            if (arms == 1 && !arm) continue;
            Rng r(seed, i);
            int b = (i / 2) % nb, z = b * 2 + arm;
            if (G) w.use_graph(&neighbors[size_t(b % G) * L * L * 8]);
            if (k == L * L) {
                w.clear();
                for (int v = 0; v < w.n; v++) w.add(v);
            } else if (arm) w.scatter(k, r);
            else w.clusters(k, M, r);
            J[z * 3]++;
            if (series) {
                long e = 0, c = 0;
                w.shape(e, c);
                J[z * 3 + 1] += e;
                J[z * 3 + 2] += c;
                if (tables) {
                    inner[i] = e;
                    parts[i] = c;
                }
            }
            if (fixed) {
                u64 h = seed ^ 0x5bd1e995a5a5a5a5ULL;
                w.key = splitmix(h) ^ (u64(i) * 0x9e3779b97f4a7c15ULL);
                w.key |= 1;
                w.now = 0;
            }
            auto& D = P[z];
            auto put = [&](int t, int f, long x) {
                size_t p = size_t(t) * F + f;
                if (p >= D.size()) D.resize((size_t(t) + t / 4 + 64) * F);
                D[p] += x;
            };
            if (series) {
                put(0, 0, k);
                put(0, 1, 1);
            }
            int t = 0;
            w.rule = change == 0 ? second : first;
            while (t < cap) {
                if (t == change) w.rule = second;
                size_t m = w.step(r);
                if (series) {
                    put(t, 2, w.fresh.size());
                    put(t, 3, w.arrivals);
                    put(t, 4, w.successes);
                    put(t, 5, w.reached.size());
                }
                t++;
                if (!m) break;
                if (series) {
                    put(t, 0, m);
                    put(t, 1, 1);
                }
                if (t == cap) t = cap + 1;
            }
            last = std::max(last, t);
            if (tables) T[i] = t;
            else {
                sum[z * 2] += t;
                sum[z * 2 + 1] += long(t) * t;
            }
        }
#pragma omp critical
        {
            for (int z = 0; z < nb * 2; z++) {
                if (sums[z].size() < P[z].size()) sums[z].resize(P[z].size());
                for (size_t j = 0; j < P[z].size(); j++) sums[z][j] += P[z][j];
            }
            for (size_t j = 0; j < starts.size(); j++) starts[j] += J[j];
            for (size_t j = 0; j < moments.size(); j++) moments[j] += sum[j];
            longest = std::max(longest, last);
        }
    }
    if (!tables && longest > cap) die("a run was still active at the cap");
    long len = series ? std::min(longest, cap) + 1 : 0;
    FILE* h = fopen(out.c_str(), "wb");
    if (!h) die("cannot write " + out);
    long head[8] = {40511, nb, runs, arms, len, F, G, cap};
    bool ok = fwrite(head, 8, 8, h) == 8 && fwrite(starts.data(), 8, starts.size(), h) == starts.size();
    vector<long> row(size_t(F) * std::max(len, 1L));
    if (len)
        for (int z = 0; z < nb * 2; z++) {
            std::fill(row.begin(), row.end(), 0);
            for (long t = 0; t < len; t++)
                for (int f = 0; f < F; f++) {
                    size_t p = size_t(t) * F + f;
                    if (p < sums[z].size()) row[f * len + t] = sums[z][p];
                }
            ok &= fwrite(row.data(), 8, F * len, h) == size_t(F * len);
        }
    if (tables)
        for (auto* x : {&T, &inner, &parts}) ok &= fwrite(x->data(), 4, x->size(), h) == x->size();
    else ok &= fwrite(moments.data(), 8, moments.size(), h) == moments.size();
    ok &= fclose(h) == 0;
    if (!ok) die("write failed " + out);
    return 0;
}

// The dual process of an additive rule (OR, LOSS), started from one site. The active set started from A contains the site after t steps
// if and only if its dual set after t steps contains a site of A. One dual step undoes one step: every site of the set is first kept with
// probability 1-gamma; then every packet of the step, on its walk v_0..v_ell, transmits from v_i to v_j (i<j) if the adoption draw of hop
// j succeeds and no cleaning occurs before hops i+1..j, and v_i joins the set if such a v_j lies in it.
// Output (int64): 40712, batches, runs, len, number of times, 4096; the times; per batch [len] runs with a nonempty set and [len] sums of
// its size N; [batches][times][4096] histogram of N over the nonempty sets (last bin: 4095 or more). shapes (one time only): int32 records
// {N, x1, y1, x2, y2, ...} of every nonempty set at that time, relative to the start site, in the order of the runs.
static int dual(const Args& a) {
    const int BINS = 4096;
    const int L = a.integer("L", 0, std::max(7, 2 * ELL + 1), 4096), runs = a.integer("runs", 0, 1, MAX_RUNS_DUAL),
              nb = a.integer("batches", 100, 1, runs), cap = a.integer("cap", 131072, 1, MAX_STEPS);
    const u64 seed = a.seed();
    const string out = a.text("out", ""), shapes = a.text("shapes", ""), list = a.text("times", "");
    const Rule rule = parse_rule(a.text("rule", ""));
    if (rule.q > 0 || rule.f > 0 || rule.h > 0) die("mode dual needs OR or LOSS");
    if (runs % nb || out.empty() || GAMMA <= 0) die("bad arguments");
    vector<long> times;
    for (size_t p = 0; p < list.size();) {
        size_t q = std::min(list.find(',', p), list.size());
        const string item = list.substr(p, q - p);
        if (item.empty() || item.size() > 9 || item.find_first_not_of("0123456789") != string::npos) die("times must be step numbers: " + list);
        times.push_back(atol(item.c_str()));
        if (times.size() > 1 && times.back() <= times[times.size() - 2]) die("times must increase");
        p = q + 1;
    }
    if (!shapes.empty() && times.size() != 1) die("shapes needs one time");
    vector<vector<long>> alive(nb), sites(nb);
    vector<long> histogram(size_t(nb) * times.size() * BINS);
    map<long, vector<int>> sets;
    bool late = false;
#pragma omp parallel
    {
        World w(L);
        w.rule = rule;
        w.how = RECT;
        w.extra = 1;
        vector<vector<long>> s(nb), m(nb);
        vector<long> local(histogram.size());
#pragma omp for schedule(dynamic, 256)
        for (int i = 0; i < runs; i++) {
            Rng r(seed, i);
            const int b = i % nb;
            w.clear();
            w.add(r.pick(w.n));
            const int start = w.active[0];
            size_t next = 0;
            for (long t = 0; !w.active.empty(); t++) {
                if (t >= cap) {
#pragma omp atomic write
                    late = true;
                    break;
                }
                const size_t N = w.active.size();
                if ((size_t)t >= s[b].size()) {
                    s[b].resize(t + t / 4 + 64);
                    m[b].resize(s[b].size());
                }
                s[b][t]++;
                m[b][t] += N;
                while (next < times.size() && times[next] < t) next++;
                if (next < times.size() && times[next] == t) {
                    local[(size_t(b) * times.size() + next) * BINS + std::min<size_t>(N, BINS - 1)]++;
                    if (!shapes.empty()) {
                        vector<int> record{int(N)};
                        for (int v : w.active) {
                            record.push_back((v / L - start / L + L + L / 2) % L - L / 2);
                            record.push_back((v % L - start % L + L + L / 2) % L - L / 2);
                        }
#pragma omp critical(record)
                        sets[i] = record;
                    }
                }
                size_t k = 0;
                for (int v : w.active) {
                    if (r.uniform() < GAMMA) w.on[v] = 0;
                    else w.active[k++] = v;
                }
                w.active.resize(k);
                if (!k) break;
                w.origins();
                w.fresh.clear();
                w.backward(r);
                for (int v : w.fresh) {
                    w.hit[v] = 0;
                    w.add(v);
                }
            }
        }
#pragma omp critical
        {
            for (int b = 0; b < nb; b++) {
                if (alive[b].size() < s[b].size()) {
                    alive[b].resize(s[b].size());
                    sites[b].resize(s[b].size());
                }
                for (size_t t = 0; t < s[b].size(); t++) {
                    alive[b][t] += s[b][t];
                    sites[b][t] += m[b][t];
                }
            }
            for (size_t j = 0; j < local.size(); j++) histogram[j] += local[j];
        }
    }
    if (late) die("a dual set was not empty at the cap");
    long len = 0;
    for (auto& x : alive)
        for (size_t t = 0; t < x.size(); t++)
            if (x[t]) len = std::max(len, long(t) + 1);
    FILE* h = fopen(out.c_str(), "wb");
    if (!h) die("cannot write " + out);
    long head[6] = {40712, nb, runs, len, (long)times.size(), BINS};
    bool ok = fwrite(head, 8, 6, h) == 6 && fwrite(times.data(), 8, times.size(), h) == times.size();
    for (int b = 0; b < nb; b++)
        for (auto* x : {&alive[b], &sites[b]}) {
            x->resize(len);
            ok &= fwrite(x->data(), 8, len, h) == size_t(len);
        }
    ok &= fwrite(histogram.data(), 8, histogram.size(), h) == histogram.size();
    ok &= fclose(h) == 0;
    if (!shapes.empty()) {
        FILE* g = fopen(shapes.c_str(), "wb");
        if (!g) die("cannot write " + shapes);
        for (auto& x : sets) ok &= fwrite(x.second.data(), 4, x.second.size(), g) == x.second.size();
        ok &= fclose(g) == 0;
    }
    if (!ok) die("write failed " + out);
    return 0;
}

static int weights(const Args& a) {
    const int L = lattice_size(a), k = initial_sites(a, L, 1), M = a.integer("M", 1, 1, k), runs = a.integer("runs", 0, 1, MAX_RUNS);
    const u64 seed = a.seed();
    const Rule rule = parse_rule(a.text("rule", ""));
    vector<long> N(ELL + 1), D(ELL + 1), J(2);
#pragma omp parallel
    {
        World w(L);
        w.rule = rule;
        vector<long> n(ELL + 1), d(ELL + 1), j(2);
#pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < runs; i++) {
            Rng r(seed, i);
            w.clusters(k, M, r);
            w.weights(r, n.data(), d.data(), j.data());
        }
#pragma omp critical
        {
            for (int i = 0; i <= ELL; i++) {
                N[i] += n[i];
                D[i] += d[i];
            }
            J[0] += j[0];
            J[1] += j[1];
        }
    }
    puts("j,packets,contaminated");
    for (int i = 1; i <= ELL; i++) printf("%d,%ld,%ld\n", i, N[i], D[i]);
    printf("-1,%ld,%ld\n", J[0], J[1]);
    return 0;
}

static int extinction(int L, const Rule& rule, int runs, int cap, int k, u64 seed) {
    vector<int> T(size_t(runs) * 2);
#pragma omp parallel
    {
        World w(L);
        w.rule = rule;
#pragma omp for schedule(dynamic, 4)
        for (long i = 0; i < 2L * runs; i++) {
            Rng r(seed, i);
            if (i & 1) w.scatter(k, r);
            else w.clusters(k, 1, r);
            int t = 0;
            while (t < cap) {
                t++;
                if (!w.step(r)) break;
                if (t == cap) t = cap + 1;
            }
            T[i] = t;
        }
    }
    puts("run,arm,T");
    for (long i = 0; i < 2L * runs; i++) printf("%ld,%c,%d\n", i / 2, "CR"[i & 1], T[i]);
    return 0;
}

static int snapshot(int L, const Rule& rule, int run, int cap, int k, u64 seed) {
    World w(L);
    w.rule = rule;
    puts("arm,t,v");
    for (int m = 0; m < 2; m++) {
        Rng r(seed, 2 * (u64)run + m);
        if (m) w.scatter(k, r);
        else w.clusters(k, 1, r);
        for (int t = 0; t <= cap; t++) {
            vector<int> a = w.active;
            std::sort(a.begin(), a.end());
            for (int v : a) printf("%c,%d,%d\n", "CR"[m], t, v);
            if (a.empty() || !w.step(r)) break;
        }
    }
    return 0;
}

static int critical_run(bool decay, int L, const Rule& rule, int runs, int steps, u64 seed) {
    vector<int> grid;
    for (double t = 8; t <= steps * 1.0001; t *= 1.4142135623730951) grid.push_back(int(t + .5));
    const size_t G = grid.size();
    vector<double> A(runs * G), S(runs * G);
#pragma omp parallel
    {
        World w(L);
        w.rule = rule;
#pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < runs; i++) {
            Rng r(seed, i);
            w.clear();
            if (decay)
                for (int v = 0; v < w.n; v++) w.add(v);
            else w.add(L / 2 * L + L / 2);
            size_t g = 0;
            for (int t = 1; t <= steps && g < G; t++) {
                size_t z = w.step(r);
                if (t == grid[g]) {
                    A[i * G + g] = z;
                    if (!decay)
                        for (int v : w.active) {
                            double x = v / L - L / 2, y = v % L - L / 2;
                            S[i * G + g] += x * x + y * y;
                        }
                    g++;
                }
                if (!z) break;
            }
        }
    }
    puts("run,t,n,r2");
    for (int i = 0; i < runs; i++)
        for (size_t g = 0; g < G; g++) printf("%d,%d,%.0f,%.0f\n", i, grid[g], A[i * G + g], S[i * G + g]);
    return 0;
}

static int arrivals(int L, const Rule& rule, int runs, int steps, int k, u64 seed) {
    const int W = ELL + 1;
    vector<double> N(size_t(runs) * W);
#pragma omp parallel
    {
        World w(L);
        w.rule = rule;
#pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < runs; i++) {
            Rng r(seed, i);
            w.clear();
            if (k > 0) {
                if (i & 1) w.scatter(k, r);
                else w.clusters(k, 1, r);
            } else {
                for (int v = 0; v < w.n; v++) w.add(v);
                for (int t = 0; t < steps && w.step(r); t++) {}
            }
            w.count_arrivals(r, &N[size_t(i) * W]);
        }
    }
    puts("run,j,n");
    for (int i = 0; i < runs; i++)
        for (int j = 0; j < W; j++) printf("%d,%d,%.0f\n", i, j, N[size_t(i) * W + j]);
    return 0;
}

static int one_step(int L, const Rule& rule, int runs, int k, u64 seed) {
    vector<long> C(L * L);
    World init(L);
    Rng r0(12345, 0);
    init.scatter(k, r0);
    const vector<int> start = init.active;
#pragma omp parallel
    {
        World w(L);
        w.rule = rule;
        vector<long> D(L * L);
#pragma omp for
        for (int i = 0; i < runs; i++) {
            Rng r(seed, i);
            w.clear();
            for (int v : start) w.add(v);
            w.step(r);
            for (int v : w.active) D[v]++;
        }
#pragma omp critical
        for (int v = 0; v < L * L; v++) C[v] += D[v];
    }
    puts("v,start,count");
    for (int v = 0; v < L * L; v++) printf("%d,%d,%ld\n", v, (int)init.on[v], C[v]);
    return 0;
}

int main(int argc, char** argv) {
    const map<string, string> keys = {{"extinction", "k steps rule"}, {"decay", "steps rule"},     {"spreading", "steps rule"},
                                      {"arrivals", "k steps rule"},   {"snapshot", "k steps rule"}, {"one_step", "k rule"},
                                      {"weights", "k M rule"},
                                      {"trajectory", "k M batches cap rule switch rule2 graph arms series fixed origins tables out"},
                                      {"dual", "batches cap rule times shapes out"}};
    const string mode = argc > 1 ? argv[1] : "";
    if (!keys.count(mode)) {
        fprintf(stderr, "usage: simulator extinction|decay|spreading|arrivals|snapshot|one_step|weights|trajectory|dual key=value ...\n");
        return 2;
    }
    const string known = " L runs seed ell gamma " + keys.at(mode) + " ";
    Args a;
    for (int i = 2; i < argc; i++) {
        char* e = strchr(argv[i], '=');
        if (!e) die(string("expected key=value: ") + argv[i]);
        string k(argv[i], e);
        if (known.find(" " + k + " ") == string::npos || a.has(k)) die("unknown or repeated key " + k);
        a.v[k] = e + 1;
    }
    ELL = a.integer("ell", 6, 1, 21);
    GAMMA = a.number("gamma", .4);
    if (!(GAMMA >= 0 && GAMMA < 1)) die("gamma must lie in [0,1)");
    if (mode == "trajectory") return trajectory(a);
    if (mode == "dual") return dual(a);
    if (mode == "weights") return weights(a);
    const bool pair = mode == "extinction" || mode == "snapshot" || mode == "one_step";
    const int L = lattice_size(a), runs = a.integer("runs", -1, mode == "snapshot" ? 0 : 1, MAX_RUNS), steps = a.integer("steps", 1, 1, MAX_STEPS),
              k = initial_sites(a, L, pair ? 1 : 0);
    const Rule rule = parse_rule(a.text("rule", ""));
    const u64 seed = a.seed();
    if (mode == "extinction") return extinction(L, rule, runs, steps, k, seed);
    if (mode == "snapshot") return snapshot(L, rule, runs, steps, k, seed);
    if (mode == "arrivals") return arrivals(L, rule, runs, steps, k, seed);
    if (mode == "one_step") return one_step(L, rule, runs, k, seed);
    return critical_run(mode == "decay", L, rule, runs, steps, seed);
}

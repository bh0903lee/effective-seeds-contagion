// Contact process in continuous time on an L x L torus with four neighbors per site, started from a listed set of sites (mode direct)
// or from one site, with the overlap numbers of listed starts with the active set (mode dual).
//
// An active site recovers at rate 1 and activates each inactive neighbor at rate lambda/4. Every active site has the total rate 1+lambda
// whatever its neighborhood, so the next event comes after an exponential time with rate |A|(1+lambda) at a uniformly chosen active
// site; an activation of an active neighbor changes nothing. Run i uses the random stream (seed, i) and belongs to batch i % batches.
// The state is recorded at the times 0, dt, 2 dt, ..., as it is just before the first later event.
//
// Usage: shapes mode=direct|dual|overlap key=value ...
//   direct   L lambda runs batches seed dt cap coords=FILE out=FILE
//            Starts every run from the sites of FILE (text, "x y" per site, taken modulo L, in the order of the file; a repeated site is
//            an error) and runs it to extinction. A run that is still active after cap recorded times is an error. No random number is
//            used for the start.
//            Output: int64 {41111, batches, runs, len, cap, L, k, P, Q, components, a0..a4, i0..i4}, float64 {lambda, dt}, uint64 {seed,
//            hash of the sites}, per batch int64 [len] active runs and [len] sums of active sites, then float64 extinction time of every run in run order.
//            P: active-inactive neighbor pairs; a_d (i_d): active (inactive) sites with d active neighbors; Q: sum of d^2 over inactive sites.
//   dual     L lambda runs batches seed dt nt select starts=FILE1,FILE2,... out=FILE
//            Starts every run from one site (drawn as the first random number of the run) and stops it after the time nt dt. At each
//            recorded time 0, dt, ..., nt dt and in each batch, the first `select` runs in the order of the run number that are active
//            at that time are used: for each start A the number X_A = |{a - z mod L : a in A, z in K}| is computed, K the active set.
//            Output: int64 {41112, batches, runs, nt, select, L, starts, extent}, float64 {lambda, dt}, uint64 seed, int64 k of each
//            start, uint64 hash of the sites of each start, then int64 [batches][nt+1] active runs, the same for the sums of |K| over all active runs, the same for the number
//            of runs used, [batches][nt+1][starts] sums of X_A, [batches][nt+1][starts][starts] sums of X_A X_B.
//            extent: largest coordinate distance of a site of a used K from the first site of its run.
//   overlap  L coords=FILE kset=FILE    prints X_A for the set K of kset (sites may repeat)
// The hash of the sites of a start is FNV-1a (64 bit) over L (8 bytes) and the sites x * L + y (4 bytes each) in the order of the file.
// Every output is the same for any number of threads.

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>
#include <omp.h>

using std::map;
using std::string;
using std::vector;
using u64 = uint64_t;

[[noreturn]] static void die(const string& message) {
    fprintf(stderr, "shapes: %s\n", message.c_str());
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
    double exponential() { return -log1p(-uniform()); }
};

struct World {
    int L, n;
    vector<int> nb, active, place;  // place[v]: index of v in active, -1 if inactive

    explicit World(int L_) : L(L_), n(L_ * L_), nb(4L * n), place(n, -1) {
        for (int v = 0; v < n; v++) {
            int x = v / L, y = v % L;
            nb[4L * v] = (x + 1) % L * L + y;
            nb[4L * v + 1] = (x + L - 1) % L * L + y;
            nb[4L * v + 2] = x * L + (y + 1) % L;
            nb[4L * v + 3] = x * L + (y + L - 1) % L;
        }
    }
    void clear() {
        for (int v : active) place[v] = -1;
        active.clear();
    }
    void add(int v) {
        if (place[v] < 0) {
            place[v] = active.size();
            active.push_back(v);
        }
    }
    void remove(int i) {
        int v = active[i], w = active.back();
        active[i] = w;
        place[w] = i;
        active.pop_back();
        place[v] = -1;
    }
};

// Sites of a text file as x * L + y, coordinates modulo L, in the order of the file.
static vector<int> read_sites(const string& file, int L, bool distinct) {
    FILE* h = fopen(file.c_str(), "r");
    if (!h) die("cannot read " + file);
    vector<int> sites;
    vector<char> seen(size_t(L) * L);
    long x, y;
    int got;
    while ((got = fscanf(h, "%ld %ld", &x, &y)) == 2) {
        const int v = int(((x % L) + L) % L) * L + int(((y % L) + L) % L);
        if (distinct && seen[v]) die("repeated site in " + file);
        seen[v] = 1;
        sites.push_back(v);
    }
    if (got != EOF || !feof(h)) die("not a list of integer pairs: " + file);
    fclose(h);
    return sites;
}

static u64 site_hash(const vector<int>& sites, int L) {
    u64 h = 14695981039346656037ULL;
    auto eat = [&](u64 value, int bytes) {
        for (int i = 0; i < bytes; i++) h = (h ^ ((value >> (8 * i)) & 255)) * 1099511628211ULL;
    };
    eat(L, 8);
    for (int v : sites) eat(u64(v), 4);
    return h;
}

// X_A(K) = number of distinct sites a - z (mod L), a in A, z in K.
struct Overlap {
    int L;
    vector<uint32_t> mark;
    uint32_t stamp = 0;
    explicit Overlap(int L_) : L(L_), mark(size_t(L_) * L_) {}
    long count(const vector<int>& A, const vector<int>& K) {
        if (++stamp == 0) {
            std::fill(mark.begin(), mark.end(), 0);
            stamp = 1;
        }
        long c = 0;
        for (int z : K) {
            const int zx = z / L, zy = z % L;
            for (int a : A) {
                int x = a / L - zx, y = a % L - zy;
                if (x < 0) x += L;
                if (y < 0) y += L;
                uint32_t& m = mark[size_t(x) * L + y];
                if (m != stamp) {
                    m = stamp;
                    c++;
                }
            }
        }
        return c;
    }
};

// k, P, Q, number of components, and the numbers of active and of inactive sites with 0..4 active neighbors.
static vector<long> geometry(const World& w) {
    vector<long> g(14);
    vector<int> d(w.n);
    for (int v : w.active)
        for (int a = 0; a < 4; a++) d[w.nb[4L * v + a]]++;
    g[0] = w.active.size();
    for (int v = 0; v < w.n; v++) {
        if (w.place[v] >= 0) {
            g[4 + d[v]]++;
        } else {
            g[9 + d[v]]++;
            g[1] += d[v];
            g[2] += long(d[v]) * d[v];
        }
    }
    vector<char> seen(w.n);
    vector<int> stack;
    for (int s : w.active) {
        if (seen[s]) continue;
        g[3]++;
        seen[s] = 1;
        stack.push_back(s);
        while (!stack.empty()) {
            const int v = stack.back();
            stack.pop_back();
            for (int a = 0; a < 4; a++) {
                const int u = w.nb[4L * v + a];
                if (w.place[u] >= 0 && !seen[u]) {
                    seen[u] = 1;
                    stack.push_back(u);
                }
            }
        }
    }
    return g;
}

struct Writer {
    string name;
    FILE* h;
    bool ok = true;
    explicit Writer(const string& out) : name(out), h(fopen((out + ".tmp").c_str(), "wb")) {
        if (!h) die("cannot write " + out);
    }
    template <class T> void put(const T* x, size_t n) { ok &= fwrite(x, sizeof(T), n, h) == n; }
    template <class T> void put(const vector<T>& x) { put(x.data(), x.size()); }
    void close() {
        ok &= fclose(h) == 0;
        if (!ok || rename((name + ".tmp").c_str(), name.c_str())) die("write failed " + name);
    }
};

int main(int argc, char** argv) {
    map<string, string> a;
    const string known = " mode L lambda runs batches seed dt cap nt select coords starts kset out ";
    for (int i = 1; i < argc; i++) {
        const string s = argv[i];
        const size_t e = s.find('=');
        if (e == string::npos) die("expected key=value: " + s);
        const string key = s.substr(0, e);
        if (known.find(" " + key + " ") == string::npos || a.count(key)) die("unknown or repeated key " + key);
        a[key] = s.substr(e + 1);
    }
    auto number = [&](const char* key) {
        if (!a.count(key)) die(string("missing ") + key);
        char* end;
        double x = strtod(a[key].c_str(), &end);
        if (a[key].empty() || *end || !std::isfinite(x)) die(string(key) + " must be a finite number");
        return x;
    };
    auto integer = [&](const char* key, double low, double high) {
        double x = number(key);
        if (x != std::floor(x) || x < low || x > high) die(string(key) + " is not an integer in the allowed range");
        return long(x);
    };
    auto allowed = [&](const string& keys) {
        for (auto& x : a)
            if ((" mode " + keys + " ").find(" " + x.first + " ") == string::npos) die("key " + x.first + " does not belong to this mode");
    };
    const string mode = a["mode"];
    const int L = integer("L", 3, 8192);

    if (mode == "overlap") {
        allowed("L coords kset");
        Overlap o(L);
        printf("%ld\n", o.count(read_sites(a["coords"], L, true), read_sites(a["kset"], L, false)));
        return 0;
    }
    if (mode != "direct" && mode != "dual") die("mode must be direct, dual or overlap");
    const long runs = integer("runs", 1, 1e12);
    const int batches = integer("batches", 1, 1e6);
    const double lambda = number("lambda"), dt = number("dt");
    if (!a.count("seed")) die("missing seed");
    char* end;
    errno = 0;
    const u64 seed = strtoull(a["seed"].c_str(), &end, 10);
    const string out = a["out"];
    if (a["seed"].empty() || *end || errno || a["seed"][0] == '-') die("seed must be a nonnegative integer");
    if (runs % batches || lambda < 0 || dt <= 0 || out.empty()) die("bad arguments");
    const double recovery = 1 / (1 + lambda);
    // every stored sum must stay far below 2^63
    const __int128 area = __int128(L) * L, limit = __int128(1) << 62;
    if (__int128(runs) * area > limit) die("runs * L^2 is too large for the stored sums");

    if (mode == "direct") {
        allowed("L lambda runs batches seed dt cap coords out");
        const int cap = integer("cap", 2, 1e9);
        const vector<int> start = read_sites(a["coords"], L, true);
        if (start.empty()) die("no sites in " + a["coords"]);
        vector<long> g;
        {
            World w(L);
            for (int v : start) w.add(v);
            g = geometry(w);
        }
        printf("geometry k=%ld P=%ld Q=%ld components=%ld active=%ld,%ld,%ld,%ld,%ld inactive=%ld,%ld,%ld,%ld,%ld\n", g[0], g[1], g[2], g[3], g[4],
               g[5], g[6], g[7], g[8], g[9], g[10], g[11], g[12], g[13]);
        vector<vector<long>> alive(batches), sites(batches);
        vector<double> T(runs);
        bool late = false;
#pragma omp parallel
        {
            World w(L);
            vector<vector<long>> s(batches), m(batches);
#pragma omp for schedule(dynamic, 1)
            for (long block = 0; block < (runs + 63) / 64; block++)
                for (long i = block * 64; i < std::min(runs, (block + 1) * 64); i++) {
                    Rng r(seed, i);
                    const int b = i % batches;
                    w.clear();
                    for (int v : start) w.add(v);
                    double t = 0;
                    long j = 0;
                    auto& x = s[b];
                    auto& y = m[b];
                    while (true) {
                        const double later = t + r.exponential() / (w.active.size() * (1 + lambda));
                        while (j * dt < later && j < cap) {
                            if ((size_t)j >= x.size()) {
                                x.resize(j + j / 4 + 64);
                                y.resize(x.size());
                            }
                            x[j]++;
                            y[j] += w.active.size();
                            j++;
                        }
                        if (j >= cap) {
#pragma omp atomic write
                            late = true;
                            break;
                        }
                        t = later;
                        const int p = r.pick(w.active.size());
                        if (r.uniform() < recovery) {
                            w.remove(p);
                            if (w.active.empty()) break;
                        } else {
                            w.add(w.nb[4L * w.active[p] + r.pick(4)]);
                        }
                    }
                    T[i] = t;
                }
#pragma omp critical
            for (int b = 0; b < batches; b++) {
                if (alive[b].size() < s[b].size()) {
                    alive[b].resize(s[b].size());
                    sites[b].resize(s[b].size());
                }
                for (size_t j = 0; j < s[b].size(); j++) {
                    alive[b][j] += s[b][j];
                    sites[b][j] += m[b][j];
                }
            }
        }
        if (late) die("a run reached the end of the recorded times");
        long len = 0;
        for (auto& x : alive)
            for (size_t j = 0; j < x.size(); j++)
                if (x[j]) len = std::max(len, long(j) + 1);
        Writer h(out);
        const long head[6] = {41111, batches, runs, len, cap, L};
        const u64 mark = site_hash(start, L);
        const double real[2] = {lambda, dt};
        h.put(head, 6);
        h.put(g);
        h.put(real, 2);
        h.put(&seed, 1);
        h.put(&mark, 1);
        for (int b = 0; b < batches; b++)
            for (auto* x : {&alive[b], &sites[b]}) {
                x->resize(len);
                h.put(*x);
            }
        h.put(T);
        h.close();
        return 0;
    }

    allowed("L lambda runs batches seed dt nt select starts out");
    const int nt = integer("nt", 1, 1e6), select = integer("select", 1, 1e9), n = L * L;
    vector<vector<int>> start;
    const string list = a["starts"];
    for (size_t p = 0; p < list.size();) {
        const size_t q = std::min(list.find(',', p), list.size());
        start.push_back(read_sites(list.substr(p, q - p), L, true));
        if (start.back().empty()) die("no sites in a start");
        p = q + 1;
    }
    const size_t S = start.size(), N = nt + 1;
    if (!S) die("missing starts");
    if (__int128(std::min<long>(runs / batches, select)) * area * area > limit) die("select * L^4 is too large for the stored sums");
    vector<long> alive(batches * N), sizes(batches * N), used(batches * N), sums(batches * N * S), products(batches * N * S * S);
    long extent = 0;
#pragma omp parallel reduction(max : extent)
    {
        World w(L);
        Overlap o(L);
        vector<long> X(S);
        // a batch is handled by one thread in the order of its run numbers, so the runs used do not depend on the threads
#pragma omp for schedule(dynamic, 1)
        for (int b = 0; b < batches; b++)
            for (long i = b; i < runs; i += batches) {
                Rng r(seed, i);
                w.clear();
                w.add(r.pick(n));
                const int origin = w.active[0];
                double t = 0;
                long j = 0;
                while (true) {
                    const double later = t + r.exponential() / (w.active.size() * (1 + lambda));
                    while (j * dt < later && j <= nt) {
                        const size_t c = b * N + j;
                        alive[c]++;
                        sizes[c] += w.active.size();
                        if (used[c] < select) {
                            used[c]++;
                            for (size_t s = 0; s < S; s++) X[s] = o.count(start[s], w.active);
                            for (size_t s = 0; s < S; s++) {
                                sums[c * S + s] += X[s];
                                for (size_t u = 0; u < S; u++) products[(c * S + s) * S + u] += X[s] * X[u];
                            }
                            for (int v : w.active) {
                                const long dx = (v / L - origin / L + L + L / 2) % L - L / 2, dy = (v % L - origin % L + L + L / 2) % L - L / 2;
                                extent = std::max(extent, std::max(std::labs(dx), std::labs(dy)));
                            }
                        }
                        j++;
                    }
                    if (j > nt) break;
                    t = later;
                    const int p = r.pick(w.active.size());
                    if (r.uniform() < recovery) {
                        w.remove(p);
                        if (w.active.empty()) break;
                    } else {
                        w.add(w.nb[4L * w.active[p] + r.pick(4)]);
                    }
                }
            }
    }
    Writer h(out);
    const long head[8] = {41112, batches, runs, nt, select, L, long(S), extent};
    const double real[2] = {lambda, dt};
    vector<long> k;
    for (auto& s : start) k.push_back(s.size());
    h.put(head, 8);
    h.put(real, 2);
    h.put(&seed, 1);
    h.put(k);
    vector<u64> marks;
    for (auto& s : start) marks.push_back(site_hash(s, L));
    h.put(marks);
    for (auto* x : {&alive, &sizes, &used, &sums, &products}) h.put(*x);
    h.close();
    return 0;
}

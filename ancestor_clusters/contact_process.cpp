// Contact process in continuous time on an L x L torus with four neighbors per site.
//
// An active site recovers at rate 1 and activates each inactive neighbor at rate lambda/4. Every active site has the total rate 1+lambda
// whatever its neighborhood, so the next event comes after an exponential time with rate |A|(1+lambda) at a uniformly chosen active
// site; an activation of an active neighbor changes nothing.
//
// Usage: contact_process key=value ...
//   L k start=cluster|random|full lambda runs batches seed dt cap [times=j1,j2,...] [shapes=FILE] out=FILE
//   start    cluster: k sites grown breadth first with shuffled neighbor order; random: k distinct sites; full: k = L*L
//   dt cap   the state is recorded at the times 0, dt, 2 dt, ..., as it is just before the first later event; a run that is still active
//            after cap recorded times is an error
//   times    indices of recorded times at which the distribution of the number of active sites is stored
//   shapes   (one time only) int32 records {n, x1, y1, x2, y2, ...} of every nonempty active set at that time, relative to the first
//            site of the start, in the order of the runs
// Output (int64 unless noted): 40711, batches, runs, len, cap, k, number of times, 4096; the times; [batches][times][4096] histogram of the
// number of active sites over the active runs (last bin: 4095 or more); per batch [len] active runs and [len] sums of active sites; then
// float64: the extinction time of every run if runs <= 2^20, otherwise the sums of T and T^2 per batch.
// Run i uses the random stream (seed, i) and belongs to batch i % batches. The int64 part does not depend on the number of threads; the
// float64 sums can differ in the last digits.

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
    fprintf(stderr, "contact_process: %s\n", message.c_str());
    fflush(stderr);
    _Exit(3);
}

static u64 splitmix(u64& x) {
    u64 z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// xorshift128+, seeded by hashing the pair (seed, run), as in simulator/simulator.cpp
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
    void full() {
        clear();
        for (int v = 0; v < n; v++) add(v);
    }
    void scatter(int k, Rng& r) {
        clear();
        while ((int)active.size() < k) add(r.pick(n));
    }
    void cluster(int k, Rng& r) {
        clear();
        add(r.pick(n));
        for (size_t i = 0; (int)active.size() < k; i++) {
            int v = active[i], order[4] = {0, 1, 2, 3};
            for (int a = 3; a; a--) std::swap(order[a], order[r.pick(a + 1)]);
            for (int a = 0; a < 4 && (int)active.size() < k; a++) add(nb[4L * v + order[a]]);
        }
    }
};

int main(int argc, char** argv) {
    map<string, string> a;
    const string known = " L k start lambda runs batches seed dt cap times shapes out ";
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
    const int L = integer("L", 3, 8192), k = integer("k", 1, double(L) * L);
    const long runs = integer("runs", 1, 1e12);
    const int batches = integer("batches", 1, 1e6), cap = integer("cap", 2, 1e9);
    const double lambda = number("lambda"), dt = number("dt");
    const u64 seed = strtoull(a.count("seed") ? a["seed"].c_str() : "0", nullptr, 10);
    const string start = a["start"], shapes = a["shapes"], out = a["out"], list = a["times"];
    if (start != "cluster" && start != "random" && start != "full") die("start must be cluster, random or full");
    if ((start == "full" && k != L * L) || runs % batches || lambda < 0 || dt <= 0 || out.empty()) die("bad arguments");
    vector<long> times;
    for (size_t p = 0; p < list.size();) {
        size_t q = std::min(list.find(',', p), list.size());
        times.push_back(atol(list.substr(p, q - p).c_str()));
        if (times.back() < 0 || (times.size() > 1 && times.back() <= times[times.size() - 2])) die("times must increase");
        p = q + 1;
    }
    if (!shapes.empty() && (times.size() != 1 || start == "full")) die("shapes needs one time and a finite start");

    const int BINS = 4096;
    const size_t nt = times.size();
    const bool keep = runs <= (1L << 20);
    const double recovery = 1 / (1 + lambda);
    vector<long> histogram(size_t(batches) * nt * BINS);
    vector<vector<long>> alive(batches), sites(batches);
    vector<double> T(keep ? runs : 0), moments(2 * batches);
    map<long, vector<int>> sets;
    bool late = false;
#pragma omp parallel
    {
        World w(L);
        vector<vector<long>> s(batches), m(batches);
        vector<double> sum(2 * batches);
        vector<long> local(histogram.size());
#pragma omp for schedule(dynamic, 1)
        for (long block = 0; block < (runs + 63) / 64; block++)
            for (long i = block * 64; i < std::min(runs, (block + 1) * 64); i++) {
                Rng r(seed, i);
                const int b = i % batches;
                if (start == "cluster") w.cluster(k, r);
                else if (start == "random") w.scatter(k, r);
                else w.full();
                const int origin = w.active[0];
                double t = 0;
                long j = 0;
                size_t next = 0;
                auto& x = s[b];
                auto& y = m[b];
                while (true) {
                    const double later = t + r.exponential() / (w.active.size() * (1 + lambda));
                    while (j * dt < later && j < cap) {
                        const size_t n = w.active.size();
                        if ((size_t)j >= x.size()) {
                            x.resize(j + j / 4 + 64);
                            y.resize(x.size());
                        }
                        x[j]++;
                        y[j] += n;
                        while (next < nt && times[next] < j) next++;
                        if (next < nt && times[next] == j) {
                            local[(size_t(b) * nt + next) * BINS + std::min<size_t>(n, BINS - 1)]++;
                            if (!shapes.empty()) {
                                vector<int> record{int(n)};
                                for (int v : w.active) {
                                    record.push_back((v / L - origin / L + L + L / 2) % L - L / 2);
                                    record.push_back((v % L - origin % L + L + L / 2) % L - L / 2);
                                }
#pragma omp critical(record)
                                sets[i] = record;
                            }
                        }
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
                if (keep) T[i] = t;
                sum[2 * b] += t;
                sum[2 * b + 1] += t * t;
            }
#pragma omp critical
        {
            for (int b = 0; b < batches; b++) {
                if (alive[b].size() < s[b].size()) {
                    alive[b].resize(s[b].size());
                    sites[b].resize(s[b].size());
                }
                for (size_t j = 0; j < s[b].size(); j++) {
                    alive[b][j] += s[b][j];
                    sites[b][j] += m[b][j];
                }
                moments[2 * b] += sum[2 * b];
                moments[2 * b + 1] += sum[2 * b + 1];
            }
            for (size_t j = 0; j < local.size(); j++) histogram[j] += local[j];
        }
    }
    if (late) die("a run reached the end of the recorded times");
    long len = 0;
    for (auto& x : alive)
        for (size_t j = 0; j < x.size(); j++)
            if (x[j]) len = std::max(len, long(j) + 1);
    FILE* h = fopen(out.c_str(), "wb");
    if (!h) die("cannot write " + out);
    const long head[8] = {40711, batches, runs, len, cap, k, (long)nt, BINS};
    bool ok = fwrite(head, 8, 8, h) == 8 && fwrite(times.data(), 8, nt, h) == nt && fwrite(histogram.data(), 8, histogram.size(), h) == histogram.size();
    for (int b = 0; b < batches; b++)
        for (auto* x : {&alive[b], &sites[b]}) {
            x->resize(len);
            ok &= fwrite(x->data(), 8, len, h) == size_t(len);
        }
    const vector<double>& last = keep ? T : moments;
    ok &= fwrite(last.data(), 8, last.size(), h) == last.size();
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

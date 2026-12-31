// Geometric factor H_A: the mean number of translations r of a start A for which A+r shares a site with an ancestor cluster K, on an
// L x L torus.
//
// Usage: overlap SHAPES L k M deg seed most [each | starts N]
//   SHAPES  file of int32 records {n, x1, y1, x2, y2, ...}, one per cluster (option shapes of contact_process and of the simulator mode dual)
//   k M     the start: M clusters of k/M sites, grown breadth first in turns with shuffled neighbor order; M = k: k random sites
//   deg     neighbors per site: 4 (contact process) or 8 (carrier model)
//   most    largest number of shapes used
//   each    print H of every shape, in the order of the file, instead of the seven numbers
//   starts  N starts are drawn, and each of them is compared with the same shapes: prints for every start the mean of H over the first and over
//           the second half of the shapes (most is then even and the file must hold as many)
// Without the option starts a new start is drawn for every shape. Prints seven numbers: shapes used; mean of H and its standard error; mean number of sites n of a
// shape and its standard error; the ratio mean(H)/(k mean(n)) and its standard error (delta method).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <utility>
#include <vector>

using std::string;
using std::vector;

struct Start {
    int L, n, deg;
    vector<char> on;
    vector<int> active;

    Start(int L_, int deg_) : L(L_), n(L_ * L_), deg(deg_), on(n) {}
    int neighbor(int v, int j) const {
        static const int D[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
        return (v / L + D[j][0] + L) % L * L + (v % L + D[j][1] + L) % L;
    }
    void add(int v) {
        on[v] = 1;
        active.push_back(v);
    }
    void draw(int k, int M, std::mt19937_64& g) {
        struct Growth {
            vector<int> queue;
            size_t next = 0;
            int a = 99, order[8];
        };
        for (int v : active) on[v] = 0;
        active.clear();
        auto pick = [&](int m) { return int((__uint128_t(g()) * m) >> 64); };
        vector<Growth> growth(M);
        for (auto& x : growth) {
            int v;
            do v = pick(n);
            while (on[v]);
            add(v);
            x.queue.push_back(v);
            x.a = deg;
        }
        for (int size = 1; size < k / M; size++)
            for (auto& x : growth)
                for (;;) {
                    if (x.a == deg) {
                        if (x.next >= x.queue.size()) {
                            fprintf(stderr, "overlap: a cluster has no free neighbor left\n");
                            exit(4);
                        }
                        for (int a = 0; a < deg; a++) x.order[a] = a;
                        for (int a = deg - 1; a; a--) std::swap(x.order[a], x.order[pick(a + 1)]);
                        x.next++;
                        x.a = 0;
                    }
                    int w = neighbor(x.queue[x.next - 1], x.order[x.a++]);
                    if (!on[w]) {
                        add(w);
                        x.queue.push_back(w);
                        break;
                    }
                }
    }
};

// Number of translations r for which A + r shares a site with the shape, counted through -r: the union over the sites y of the shape of A - y.
static size_t translations(const Start& A, const vector<int>& shape, vector<char>& used, vector<int>& touched) {
    const int L = A.L;
    touched.clear();
    for (size_t j = 0; j < shape.size(); j += 2) {
        int dx = ((shape[j] % L) + L) % L, dy = ((shape[j + 1] % L) + L) % L;
        for (int a : A.active) {
            int x = a / L - dx, y = a % L - dy;
            if (x < 0) x += L;
            if (y < 0) y += L;
            int w = x * L + y;
            if (!used[w]) {
                used[w] = 1;
                touched.push_back(w);
            }
        }
    }
    for (int w : touched) used[w] = 0;
    return touched.size();
}

int main(int argc, char** argv) {
    const string option = argc > 8 ? argv[8] : "";
    if (argc != 8 && !(argc == 9 && option == "each") && !(argc == 10 && option == "starts")) {
        fprintf(stderr, "usage: overlap SHAPES L k M deg seed most [each | starts N]\n");
        return 2;
    }
    const int starts = option == "starts" ? atoi(argv[9]) : 0;
    const int L = atoi(argv[2]), k = atoi(argv[3]), M = atoi(argv[4]), deg = atoi(argv[5]);
    const uint64_t seed = strtoull(argv[6], nullptr, 10);
    const long most = atol(argv[7]);
    if (L < 3 || L > 8192 || k < 1 || M < 1 || k % M || k > L * L || (deg != 4 && deg != 8) || (option == "starts" && (starts < 1 || most < 2 || most % 2))) {
        fprintf(stderr, "overlap: bad arguments\n");
        return 2;
    }
    vector<vector<int>> shapes;
    FILE* f = fopen(argv[1], "rb");
    int z;
    bool ok = f != nullptr;
    while (ok && (long)shapes.size() < most && fread(&z, 4, 1, f) == 1) {
        ok = z >= 1 && z <= 1 << 26;
        if (!ok) break;
        vector<int> q(2 * size_t(z));
        ok = fread(q.data(), 4, q.size(), f) == q.size();
        shapes.push_back(q);
    }
    if (f) fclose(f);
    const int m = shapes.size();
    if (!ok || m < 2) {
        fprintf(stderr, "overlap: cannot read at least two shapes from %s\n", argv[1]);
        return 3;
    }
    if (starts) {
        if (m != most) {
            fprintf(stderr, "overlap: only %d shapes in %s\n", m, argv[1]);
            return 3;
        }
        vector<double> mean(2 * size_t(starts));
#pragma omp parallel
        {
            Start A(L, deg);
            vector<char> used(A.n);
            vector<int> touched;
#pragma omp for schedule(dynamic, 1)
            for (int i = 0; i < starts; i++) {
                std::seed_seq sequence{uint32_t(seed), uint32_t(seed >> 32), uint32_t(i)};
                std::mt19937_64 g(sequence);
                A.draw(k, M, g);
                for (int j = 0; j < m; j++) mean[2 * i + (j >= m / 2)] += double(translations(A, shapes[j], used, touched)) / (m / 2);
            }
        }
        for (int i = 0; i < starts; i++) printf("%.10g %.10g\n", mean[2 * i], mean[2 * i + 1]);
        return 0;
    }
    vector<double> H(m);
#pragma omp parallel
    {
        Start A(L, deg);
        vector<char> used(A.n);
        vector<int> touched;
#pragma omp for schedule(dynamic, 8)
        for (int i = 0; i < m; i++) {
            std::seed_seq sequence{uint32_t(seed), uint32_t(seed >> 32), uint32_t(i)};
            std::mt19937_64 g(sequence);
            A.draw(k, M, g);
            H[i] = translations(A, shapes[i], used, touched);
        }
    }
    if (argc == 9) {
        for (double h : H) printf("%.0f\n", h);
        return 0;
    }
    double s = 0, q = 0, n = 0, n2 = 0;
    for (int i = 0; i < m; i++) {
        s += H[i];
        q += H[i] * H[i];
        double sites = shapes[i].size() / 2;
        n += sites;
        n2 += sites * sites;
    }
    s /= m;
    n /= m;
    double ratio = s / (k * n), e2 = 0;
    for (int i = 0; i < m; i++) {
        double e = H[i] - ratio * k * (shapes[i].size() / 2.);
        e2 += e * e;
    }
    printf("%d %.8g %.4g %.8g %.4g %.8g %.4g\n", m, s, std::sqrt((q / m - s * s) / (m - 1)), n, std::sqrt((n2 / m - n * n) / (m - 1)), ratio,
           std::sqrt(e2 / m / (m - 1)) / (k * n));
}

// One realization of the contact process on an L x L torus from the fully active state: prints row,column of every site active at time t.
// By self-duality the set of active sites has the distribution of the set of starting sites whose contagion is alive at time t.
//
// Usage: contact_snapshot L t lambda seed      (Fig. 1(a) of the paper: 200 54.25 1.4014545 1)

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: contact_snapshot L t lambda seed\n");
        return 2;
    }
    const int L = atoi(argv[1]);
    const double t = atof(argv[2]), lambda = atof(argv[3]);
    if (L < 3 || L > 8192 || t < 0 || lambda < 0) return 2;
    std::mt19937_64 g(atoll(argv[4]));
    std::uniform_real_distribution<double> uniform(0, 1);
    std::vector<int> active(L * L), place(L * L);
    for (int i = 0; i < L * L; i++) active[i] = place[i] = i;
    double now = 0;
    while (active.size()) {
        now += -std::log(1 - uniform(g)) / (active.size() * (1 + lambda));
        if (now > t) break;
        const int j = uniform(g) * active.size(), v = active[j];
        if (uniform(g) * (1 + lambda) < 1) {
            const int w = active.back();
            active[j] = w;
            place[w] = j;
            active.pop_back();
            place[v] = -1;
        } else {
            int r = v / L, q = v % L;
            const int d = uniform(g) * 4;
            if (d == 0) r = (r + 1) % L;
            if (d == 1) r = (r + L - 1) % L;
            if (d == 2) q = (q + 1) % L;
            if (d == 3) q = (q + L - 1) % L;
            const int w = r * L + q;
            if (place[w] < 0) {
                place[w] = active.size();
                active.push_back(w);
            }
        }
    }
    for (int v : active) printf("%d,%d\n", v / L, v % L);
}

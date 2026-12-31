"""python ancestor_clusters/tests/test_effective_seeds.py   Tests of effective_seeds.py on constructed distributions, and consistency of the supplied
tables effective_seeds, quantile_shift and no_fit (no simulation; a few seconds)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import effective_seeds as E  # noqa: E402
from common import ROOT  # noqa: E402

if not __debug__:
    sys.exit("run the tests without -O")

# known law: k independent sites with an exponential survival. The effective number of k/10 sites is k/10; their shift from k sites, in decay times, approaches ln 10 for large k
t, u = np.arange(0, 60, 0.5), E.SHOWN
S1 = 0.3 * np.exp(-0.2 * t)
for k in (100, 1000, 10000):
    many, few = E.quantile(t, (1 - S1) ** k, u), E.quantile(t, (1 - S1) ** (k / 10), u)
    n = np.log(u) / np.log1p(-np.exp(np.interp(few, t, np.log(S1))))
    assert np.abs(n / (k / 10) - 1).max() < 0.01, (k, n)
    assert k < 1000 or np.abs(0.2 * (many - few) - np.log(10)).max() < 0.02, k  # for k = 100, S1 is not small at these times
print("constructed distributions: effective number and shift")

# quantiles from a grid of times against those of the sample, plateaus, values outside the known range, resamples with equal weights
random = np.random.default_rng(1)
x, grid = np.sort(random.gumbel(size=100000)), np.arange(-3, 12, 0.1)
assert np.abs(E.quantile(grid, np.searchsorted(x, grid, "right") / len(x), u) - E.exact_quantile(x, u)).max() < 0.01
q = E.quantile(np.arange(4.0), np.array([0.2, 0.4, 0.4, 0.8]), np.array([0.6, 0.4, 0.1, 0.9]))
assert abs(q[0] - 2.4137) < 1e-3 and q[1] == 1 and np.isnan(q[2:]).all()
T = random.exponential(size=5000)
assert np.allclose(E.exact_quantile_resampled(T, np.ones((1, 100)), u)[0], E.exact_quantile(T, u))
weights = random.multinomial(100, np.full(100, 0.01), 3)
for w, row in zip(weights, E.exact_quantile_resampled(T, weights / 100, u)):
    assert np.allclose(row, E.exact_quantile(np.repeat(T, w[np.arange(len(T)) % 100]), u))
print("quantiles: interpolation, plateaus, resamples")

# supplied tables: the entries at the median, the definition of the shift, and the shift of the mean as in no_fit
get = lambda name: pd.read_csv(ROOT / "results" / "ancestor_clusters" / f"{name}.csv")
key = ["case", "k", "L"]
seeds, shift, fits, laws = get("effective_seeds").set_index(key), get("quantile_shift"), get("no_fit"), get("laws").set_index("case")
assert len(seeds) == 27 and len(shift) == 27 * len(E.U)
median = shift[shift.u == 0.5].set_index(key).loc[seeds.index]
assert np.allclose(median.k_eff, seeds.k_eff, rtol=1e-6) and np.allclose(median.k_eff_pred, seeds.k_eff_pred, rtol=1e-6)
contact = get("contact_distance")
mu = laws.mu.to_dict() | {f"cp-{e:g}": m for e, m in zip(contact.eps, contact.mu)}
assert np.allclose(shift.case.map(mu) * (shift.t_R - shift.t_C), shift["shift"], rtol=1e-5)
assert shift.shift_pred_se.isna().equals(shift.shift_pred.isna())
identity, squares = get("early_identity"), pd.read_csv(ROOT / "results" / "figure_values" / "fig6_time_course.csv").query("series != 'line'")
assert list(squares.step) == list(identity.t) and np.allclose(squares.ln_nR_over_nC, identity.predicted) and np.allclose(squares.standard_error, identity.predicted_se)
for name, d in shift.groupby(key):
    middle = d[d.u.between(0.04, 0.96)]
    assert abs(np.abs(middle["shift"] - seeds.mean_shift[name]).max() - seeds.shift_deviation[name]) < 1e-5, name
    assert abs(middle.k_eff.max() / seeds.k_eff_max[name] - 1) < 1e-6 and abs(middle.k_eff.min() / seeds.k_eff_min[name] - 1) < 1e-6, name
m = fits[fits.series.isin(["number", "distance"])].set_index(key).mudT
common = [i for i in seeds.index if i in m.index]
assert len(common) == 22 and np.abs(m[common] - seeds.mean_shift[common]).max() < 2e-3
print(f"supplied tables: {len(seeds)} pairs of starts, {len(shift)} quantiles, consistent")

"""Statistical errors of the critical points by resampling.

    python analysis/critical_points.py --out FOLDER             from the batch sums in data/; within about 5% of the values of the paper
    python analysis/critical_points.py --raw raw --out FOLDER   from all runs saved by rerun.py --save raw, as in the paper: 2,000
                                                                resamples of whole runs (about half an hour per setting on one core)

Writes FOLDER/<setting>/critical_point_errors.csv: standard error of each of the eight estimates of every rule, the number of
resamples, and how many of them gave an estimate (the conditions are those of estimators.root). FOLDER may not lie in data/ or results/ of the
repository: the errors from the batch sums must not replace those from whole runs, which the intervals of the paper use."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import estimators as E
from common import CONFIG, SETTINGS, cells, need, new_output


def raw_curves(folder, setting, mode, rule, L):
    calls = cells("main", setting)
    out = []
    for name in calls.index[calls.index.str.startswith(f"{mode}-{rule}-{L}-")]:
        v = pd.read_csv(Path(folder) / "main" / setting / f"{name}.csv.gz").pivot(index="run", columns="t", values="n")
        need(len(v) == calls.runs[name] and v.notna().all().all(), "runs missing in", name)
        out.append((calls.beta[name], v.columns.values.astype(float), v.values))
    need(out, "no curves", setting, mode, rule, L)
    return out


def resample(setting, get, resamples):
    """One random generator per setting, used for all rules, lattices, run types and windows in this order."""
    z = CONFIG["main"]
    rng = np.random.default_rng([z[setting]["seed"], False])
    rows = []
    for rule in z["rules"]:
        e, r = {}, {}
        for L in z[setting]["critical_L"]:
            for mode in ("decay", "spreading"):
                c = get(setting, mode, rule, L)
                full = c[0][1][-1]
                for window in (full, full / 2):
                    k = mode, L, int(window)
                    e[k], values = E.estimate(c, window, resamples, rng)
                    values = values[np.isfinite(values)]
                    r[k] = dict(rule=rule, run=mode, L=L, window=int(window), standard_error=float(values.std(ddof=1)) if len(values) > 1 else np.nan, resamples=resamples, valid=len(values))
                    rows.append(r[k])
        main = ("decay", z[setting]["critical_L"][0], z["critical"]["decay_steps"]), ("spreading", z[setting]["critical_L"][0], z["critical"]["spreading_steps"])
        center = E.combine(e, *main)[0]
        s = E.statistical_error(center, *(r[k] for k in main))
        print(f"{setting} {rule}: beta_c = {center:.6f}, statistical error {100 * s:.4f}%, fewest valid resamples {min(x['valid'] for x in r.values())}", flush=True)
    return rows


def save(rows, file):
    file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).assign(standard_error=[repr(r["standard_error"]) for r in rows]).to_csv(file, index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", metavar="FOLDER")
    p.add_argument("--out", metavar="FOLDER", required=True)
    p.add_argument("--settings", nargs="+", default=SETTINGS, choices=SETTINGS)
    a = p.parse_args()
    out = new_output(a.out)
    for s in a.settings:
        save(resample(s, (lambda *k: raw_curves(a.raw, *k)) if a.raw else E.curves, CONFIG["main"]["critical"]["resamples"]), out / s / "critical_point_errors.csv")

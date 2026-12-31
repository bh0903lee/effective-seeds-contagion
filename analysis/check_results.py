"""Rebuild the summaries of the main and the discount experiment from data/ (with the stored errors of the critical points), the values of the
illustration of Fig. 3 (which runs the simulator) and the index of numbers (which reads the supplied results of the other simulations), and
compare them with results/. Nothing is written into results/.

    python analysis/check_results.py                 compare (exit code 1 if anything differs)
    python analysis/check_results.py --out FOLDER    also write the recomputed files; FOLDER may not lie in data/ or results/
    python analysis/check_results.py --out FOLDER --no-compare     for your own simulations (DATA_DIR)

A recomputed number x agrees with the stored one if they differ by at most 1e-8 max(|x|, 1e-12); all other entries are compared as
text and must be equal, among them the formatted values, sources and calculations of numbers_in_text.csv."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import discount_experiment
import illustration
import main_experiment
import text_numbers
from common import RESULTS, need, new_output, save


# values shown in Figs. 1, 2, 4, 6, 8 and 9: written by ancestor_clusters/figure_values.py from simulator outputs that are not in the repository
SUPPLIED = ("fig1a", "fig1b", "fig1c", "fig2", "fig4", "fig6", "fig8", "fig9")


def recompute():
    """folder/name -> data frame"""
    out = {f"summaries/{k}": pd.DataFrame(v) for k, v in {**main_experiment.summaries(), **discount_experiment.summaries()}.items()}
    out.update({f"figure_values/{k}": pd.DataFrame(v) for k, v in illustration.values().items()})
    out["numbers_in_text"] = text_numbers.entries()
    return out


def differences(new, file):
    """Differing entries of one file. An entry is compared as a number where the recomputed one is a number, otherwise as text."""
    if not file.exists():
        return ["file missing"]
    old = pd.read_csv(file, dtype=str, keep_default_na=False)
    if list(old.columns) != list(new.columns) or len(old) != len(new):
        return ["other columns or number of rows"]
    out = []
    for c in new.columns:
        a, b = new[c].map(lambda v: "" if v is None or v != v else v), old[c]
        for i, (x, y) in enumerate(zip(a, b)):
            if isinstance(x, (float, int, np.floating, np.integer)) and not isinstance(x, bool):
                try:
                    same = np.isfinite(float(y)) and abs(x - float(y)) <= 1e-8 * max(abs(x), 1e-12)
                except ValueError:
                    same = False
            else:
                same = str(x) == y
            if not same:
                out.append(f"row {i + 2}, {c}: {x} instead of {y}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", metavar="FOLDER", type=Path)
    p.add_argument("--no-compare", action="store_true")
    a = p.parse_args()
    need(a.out or not a.no_compare, "--no-compare needs --out")
    if a.out:
        new_output(a.out)
    new = recompute()
    if a.out:
        for name, d in new.items():
            save({Path(name).name: d}, a.out / Path(name).parent)
        print(f"{len(new)} files written to {a.out}")
    if a.no_compare:
        return 0
    bad = 0
    for name, d in new.items():
        x = differences(d, RESULTS / f"{name}.csv")
        bad += bool(x)
        print(f"{name}: {len(d)} rows, {len(x)} different" + "".join(f"\n    {v}" for v in x[:5]))
    known = set(new)
    for f in sorted([*RESULTS.glob("*.csv"), *(RESULTS / "summaries").glob("*.csv"), *(RESULTS / "figure_values").glob("*.csv")]):
        if str(f.relative_to(RESULTS).with_suffix("")) not in known and not f.name.startswith(SUPPLIED):
            bad += 1
            print("not recomputed:", f.relative_to(RESULTS))
    print("all checked files agree" if not bad else f"{bad} files differ")
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())

"""Run simulator calls of the paper again and compare the SHA-256 of their output with data/<experiment>/<setting>/cells.csv.

    python analysis/rerun.py --sample                       eight short calls in the four simulator modes used (one to two minutes)
    python analysis/rerun.py main base first_step-160       one call (the one-step runs at L = 160)
    python analysis/rerun.py main base distance-OR-160      every call whose name starts with this text (here eight)
    python analysis/rerun.py main base distance             all 80 calls of distance matching in base (400,000 or 100,000 runs per start each)
    python analysis/rerun.py all --save raw                 everything, keeping the output as raw/<experiment>/<setting>/<cell>.csv.gz

The number of threads is OMP_NUM_THREADS. With --save the command can be started again: stored outputs are unpacked and their hash is
checked; only missing or different ones are run. With --save FOLDER an output with another hash is kept apart in
FOLDER/different/<experiment>/<setting>/ and never enters the summaries.

Exit code: 0 all outputs identical; 1 at least one output differs; 2 at least one call failed (also if others differ)."""
import argparse
import gzip
import os
import subprocess
import sys
import time
from pathlib import Path

from common import EXPERIMENTS, SETTINGS, cells, need, sha256, simulate

SAMPLE = {("main", "base"): ["preliminary-decay-OR-256-0.048712", "first_step-160"], ("main", "slow"): ["preliminary-spreading-XOR-512-0.021585"],
          ("discount", "base"): ["locate-XOR-160-01", "locate-COIN_tot-160-01"], ("discount", "long"): ["locate-FADE_1-160-00", "calibration-160"],
          ("discount", "slow"): ["first_step-320"]}


def stored(file):
    """Unpacked content of a stored output, or None if it is missing or damaged."""
    try:
        return gzip.decompress(file.read_bytes())
    except (OSError, EOFError, gzip.zlib.error):
        return None


def store(file, content):
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_suffix(".part")
    with gzip.open(part, "wb", compresslevel=4) as h:
        h.write(content)
    os.replace(part, file)


def rerun(experiment, setting, names, save=None, run=simulate):
    """Returns the state of every call: identical, different or failed."""
    calls, state = cells(experiment, setting), {}
    for name in names:
        row, start = calls.loc[name], time.time()
        file = Path(save) / experiment / setting / f"{name}.csv.gz" if save else None
        apart = Path(save) / "different" / experiment / setting / f"{name}.csv.gz" if save else None
        if file is not None and file.exists():
            old = stored(file)
            if old is not None and sha256(old) == row.sha256:
                state[name] = "identical"
                continue
            print(f"{experiment} {setting} {name}: the stored output is damaged or different and is run again", flush=True)
            file.unlink()
        try:
            out = run(setting, row)
        except (subprocess.CalledProcessError, OSError) as e:
            state[name] = "failed"
            print(f"{experiment} {setting} {name}: FAILED, {e} {getattr(e, 'stderr', None) or b''}", flush=True)
            continue
        state[name] = "identical" if sha256(out) == row.sha256 else "different"
        if file is not None:
            if state[name] == "identical":
                store(file, out)
                apart.unlink(missing_ok=True)
            else:
                store(apart, out)
        print(f"{experiment} {setting} {name}: {state[name] if state[name] == 'identical' else 'DIFFERENT'} ({time.time() - start:.1f} s)", flush=True)
    return state


def exit_code(states):
    return 2 if "failed" in states else 1 if "different" in states else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("selection", nargs="*", help="all | EXPERIMENT [SETTING [PREFIX]]")
    p.add_argument("--sample", action="store_true")
    p.add_argument("--save", metavar="FOLDER")
    a = p.parse_args()
    need(a.sample != bool(a.selection), "give a selection or --sample")
    if a.sample:
        chosen = SAMPLE
    else:
        s = a.selection + [None] * (3 - len(a.selection))
        chosen = {(x, y): [c for c in cells(x, y).index if s[2] is None or c.startswith(s[2])] for x in EXPERIMENTS if s[0] in ("all", x) for y in SETTINGS if s[1] in (None, y)}
    need(any(chosen.values()), "nothing selected")
    state = {f"{x} {y} {c}": v for (x, y), names in chosen.items() for c, v in rerun(x, y, names, a.save).items()}
    for kind in ("different", "failed"):
        found = [c for c, v in state.items() if v == kind]
        print(f"{len(found)} {kind}" + "".join(f"\n  {c}" for c in found))
    return exit_code(state.values())


if __name__ == "__main__":
    sys.exit(main())

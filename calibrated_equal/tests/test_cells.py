"""python calibrated_equal/tests/test_cells.py   Cell definitions of groups D and E (TEST_THREADS, default 4).

1. The arguments of every cell of the main stage against a second list, built independently in this file.
2. The recorded simulator calls (data/calibrated_equal/cells.csv), if the file is present, are these cells; the recorded final cap may be larger.
3. A few cells with very few runs: the store accepts them, a second request reads them without simulating, and their extinction times
   agree with the simulator mode extinction."""
import atexit
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

if not __debug__:
    sys.exit("run without python -O: the checks use assert")
ROOT = Path(__file__).resolve().parent.parent
tmp = Path(tempfile.mkdtemp(prefix="calibrated"))
atexit.register(shutil.rmtree, tmp, ignore_errors=True)
os.environ["OUTPUT_DIR"] = str(tmp)
os.environ["OMP_NUM_THREADS"] = os.environ.get("TEST_THREADS", "4")
sys.path.insert(0, str(ROOT))
import drive as D
from common import SETTINGS, SIM, Ctx

rates = pd.read_csv(ROOT.parent / "config" / "matched_rates.csv", dtype={"beta": str, "parameter": str}).set_index(["setting", "rule", "L"])
NAME = dict(FADEd="FADE_delta", COINd="COIN_delta", COINt="COIN_tot")
SEED = 8_000_000_000


def rule_text(setting, rule, beta):
    p = float(rates.parameter[setting, NAME.get(rule, rule), 160]) if rule in ("FADE", *NAME) else None
    kind = dict(OR="0,0,0,0,0", XOR="1,0,0,0,0", COIN="0,0,0,0.5,0", LOSS="0,0.06,0,0,0", FADE=f"0,0,{p},0,0", FADEd=f"0,0,{p},0,0", COINd=f"0,0,0,{p},0", COINt=f"0,0,0,{p},0")[rule]
    return f"{kind},{beta:.8f}"


def expected():
    """Cell name -> arguments. D: FADE_delta, COIN_delta and COIN_tot at their matched adoption probabilities (400,000 runs per start) and at
    0.97 and 1.03 times these (40,000). E: XOR, COIN, FADE and LOSS at the adoption probability matched for OR (100,000)."""
    out, places = {}, [(s, L) for s in ("base", "long", "slow") for L in (160, 320)]
    common = lambda s, L, runs, seed, rule: dict(L=L, k=L * L // 100, M=1, runs=runs, batches=100, cap=131072, seed=seed, ell=SETTINGS[s]["ell"], gamma=SETTINGS[s]["gamma"], rule=rule, arms=2, series=1)
    for i, (s, L, r) in enumerate((s, L, r) for s, L in places for r in ("FADEd", "COINd", "COINt")):
        beta = float(rates.beta[s, NAME[r], L])
        out[f"D-{s}-{L}-{r}"] = common(s, L, 400000, SEED + 100 * i, rule_text(s, r, beta))
        for j, x in enumerate((0.97, 1.03)):
            out[f"sens-{s}-{L}-{r}-{j}"] = common(s, L, 40000, SEED + 1_000_000 + 100 * i + j, rule_text(s, r, beta * x))
    for i, (s, L, r) in enumerate((s, L, r) for s, L in places for r in ("XOR", "COIN", "FADE", "LOSS")):
        out[f"E-{s}-{L}-{r}"] = common(s, L, 100000, SEED + 20_000_000 + 100 * i, rule_text(s, r, float(rates.beta[s, "OR", L])))
    return out


main = Ctx("main")
cells = {c.key: c for g in D.ORDER for c in D.CELLS[g](main)}
want = expected()
assert set(cells) == set(want) and len(cells) == 18 + 36 + 24, sorted(set(cells) ^ set(want))
for k, c in cells.items():
    assert c.args == want[k], (k, c.args, want[k])
assert len({c.args["seed"] for c in cells.values()}) == len(cells)
print("ok  78 cells of the main stage equal a second list; all seeds differ", flush=True)

record = ROOT.parent / "data" / "calibrated_equal" / "cells.csv"
if record.exists():
    r = pd.read_csv(record).set_index("cell")
    assert set(r.index) == set(cells)
    for k, c in cells.items():
        a = json.loads(r.arguments[k])
        assert a["cap"] >= c.args["cap"] and {**a, "cap": c.args["cap"]} == c.args, k
    print("ok  the recorded simulator calls are these cells", flush=True)
else:
    print("--  no record of simulator calls (data/calibrated_equal/cells.csv)", flush=True)

test = Ctx("test")
few = [D.CELLS[g](test)[i] for g, i in (("E", 0), ("E", 7), ("D", 1))]
for c in few:
    d = test.run(c)
    stamp = test.files(c)[0].stat().st_mtime_ns
    again = test.run(c)
    assert test.files(c)[0].stat().st_mtime_ns == stamp and all(np.array_equal(d[k], again[k]) for k in d)
    a = c.args
    out = subprocess.run([str(SIM), "extinction", f"L={a['L']}", f"k={a['k']}", f"runs={a['runs']}", "steps=131072", f"seed={a['seed']}", f"ell={a['ell']}", f"gamma={a['gamma']}", f"rule={a['rule']}"],
                         capture_output=True, check=True).stdout
    T = pd.read_csv(io.BytesIO(out)).pivot(index="run", columns="arm", values="T")
    assert np.array_equal(T[["C", "R"]].values, d["T"]), c.key
print(f"ok  {len(few)} cells with few runs: stored, read again without simulating, extinction times equal the mode extinction", flush=True)
print("all tests passed")

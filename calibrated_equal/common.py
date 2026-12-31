"""Stages, random-number seeds, rules, inputs and the verified store of simulator results (as in timing_scope/common.py).

Inputs: config/experiments.json, config/matched_rates.csv (adoption probabilities at matched extinction time and calibrated parameters),
results/summaries/ (critical points and placement effects of the main experiment) and the cells of group M of the timing-and-scope
experiment, which must have been run. Cell names use FADEd, COINd and COINt for FADE_delta, COIN_delta and COIN_tot.
All failures raise ordinary exceptions (never assert), so python -O cannot skip a check."""

import csv, functools, hashlib, json, os, shutil, subprocess, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT.parent / "config"
SUMMARIES = ROOT.parent / "results" / "summaries"
TIMING = ROOT.parent / "timing_scope"
SIM, SOURCE = (ROOT.parent / "simulator" / "simulator", ROOT.parent / "simulator" / "simulator.cpp")
GROUPS = ("D", None, "E")
BATCHES, CAP, CAP_MAX = (100, 131072, 1 << 22)
STAGES = {
    "main": dict(seed=8000000000, runs=dict(D=400000, E=100000), sens=40000),
    "smoke": dict(seed=8400000000, runs=dict(D=200, E=200), sens=200),
    "test": dict(seed=8600000000, runs=dict(D=200, E=200), sens=200),
}
KINDS = dict(main=0, sens=1)


class Missing(Exception):
    """A cell that has not been produced yet."""


def need(ok, *why):
    if not ok:
        raise ValueError(" ".join(map(str, why)))


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


@functools.lru_cache(None)
def _sha_at(f, mtime, size):
    return sha(f)


def sha_static(f):
    s = os.stat(f)
    return _sha_at(str(f), s.st_mtime_ns, s.st_size)


def dump(x, f):
    t = str(f) + ".tmp"
    with open(t, "w") as h:
        json.dump(x, h, indent=1)
        h.flush()
        os.fsync(h.fileno())
    os.replace(t, f)


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


SETTINGS = json.load(open(CONFIG / "experiments.json"))["settings"]
NAME = dict(OR="OR", XOR="XOR", COIN="COIN", FADE="FADE", FADEd="FADE_delta", COINd="COIN_delta", COINt="COIN_tot")


@functools.lru_cache(None)
def matched_rate(setting, rule, L):
    """(adoption probability at matched extinction time, target extinction time) from config/matched_rates.csv."""
    for r in csv.DictReader(open(CONFIG / "matched_rates.csv")):
        if (r["setting"], r["rule"], int(r["L"])) == (setting, NAME[rule], L):
            return (float(r["beta"]), float(r["target"]))
    need(False, "no matched rate", setting, rule, L)


@functools.lru_cache(None)
def fade_f(setting):
    return calibrated(setting, "FADE")


@functools.lru_cache(None)
def calibrated(setting, name):
    """f or h of the rules calibrated to XOR (FADE_delta, COIN_delta: placement discount; FADE, COIN_tot: total transmission)."""
    return next(
        (float(r["parameter"]) for r in csv.DictReader(open(CONFIG / "matched_rates.csv")) if (r["setting"], r["rule"]) == (setting, name))
    )


@functools.lru_cache(None)
def critical(setting, rule):
    """Estimated critical point (rules OR, XOR, COIN, FADE, LOSS)."""
    return next(
        (
            float(r["beta_c"])
            for r in csv.DictReader(open(SUMMARIES / "critical_points.csv"))
            if (r["setting"], r["rule"]) == (setting, rule)
        )
    )


@functools.lru_cache(None)
def main_y(setting, rule, L, beta):
    """Placement effect at beta by straight-line interpolation of the main experiment (eight distances and the matched run); nan outside their range."""
    d = sorted(
        (
            (float(r["beta"]), float(r["y"]))
            for f in ("placement_effects_by_distance.csv", "placement_effects.csv")
            for r in csv.DictReader(open(SUMMARIES / f))
            if (r["setting"], r["rule"], int(r["L"])) == (setting, rule, L) and r.get("matching") != "distance"
        )
    )
    b, y = zip(*d)
    return float(np.interp(beta, b, y)) if b[0] <= beta <= b[-1] else float("nan")


RULES = ("OR", "COIN", "XOR", "FADE", "LOSS", "FADEd", "COINd", "COINt")


def rule(name, beta, setting):
    """Simulator rule string q,c,f,h,perm,beta."""
    x = {
        "OR": lambda: "0,0,0,0,0",
        "XOR": lambda: "1,0,0,0,0",
        "COIN": lambda: "0,0,0,0.5,0",
        "FADE": lambda: f"0,0,{fade_f(setting)},0,0",
        "LOSS": lambda: "0,0.06,0,0,0",
        "FADEd": lambda: f"0,0,{calibrated(setting, 'FADE_delta')},0,0",
        "COINd": lambda: f"0,0,0,{calibrated(setting, 'COIN_delta')},0",
        "COINt": lambda: f"0,0,0,{calibrated(setting, 'COIN_tot')},0",
    }[name]()
    return f"{x},{beta:.8f}"


class Cell:
    """One simulator call. info: labels used by the analysis."""

    def __init__(self, group, key, args, **info):
        self.group, self.key, self.args, self.info = (group, key, args, info)


class Ctx:

    def __init__(self, stage):
        need(stage in STAGES, "stage", stage)
        self.stage = stage
        self.S = STAGES[stage]
        self.dir = Path(os.environ.get("OUTPUT_DIR", ROOT / "out")) / stage
        self.raw, self.results = (self.dir / "raw", self.dir / "results")

    def seed(self, group, kind, idx, j=0):
        """stage + group x 10^7 + kind x 10^6 + cell x 100 + point. A run inside a cell uses the stream (seed, 2 run + arm)."""
        need(0 <= idx < 10000 and 0 <= j < 100, "seed index")
        return self.S["seed"] + GROUPS.index(group) * 10000000 + KINDS[kind] * 1000000 + idx * 100 + j

    def log(self, *x):
        self.dir.mkdir(parents=True, exist_ok=True)
        s = now() + " " + " ".join(map(str, x))
        print(s, flush=True)
        with open(self.dir / "STATUS", "a") as h:
            h.write(s + "\n")

    def files(self, cell):
        d = self.raw / cell.group
        return (d / (cell.key + ".npz"), d / (cell.key + ".json"))

    def verify(self, cell):
        """True if the stored cell is complete and was made by this simulator with these arguments; raise if it is altered or stale."""
        f, m = self.files(cell)
        if not m.exists():
            return False
        d = json.load(open(m))
        need(f.exists() and d["args"] == cell.args, "stored cell has other arguments", cell.key)
        need(d["source"] == sha_static(SOURCE) and d["binary"] == sha_static(SIM), "stored cell was made by another simulator", cell.key)
        need(d["sha256"] == sha(f), "altered cell", cell.key)
        return True

    def run(self, cell):
        """Run one simulator call unless a verified result exists. A cell in which a run is still active at the cap is discarded before it is stored and repeated with twice the cap (same seed, so the runs only become longer)."""
        need(cell.args is not None, "no arguments", cell.key)
        if self.verify(cell):
            return self.load(cell)
        th = os.environ.get("OMP_NUM_THREADS", "")
        need(th.isdigit() and int(th) > 0, "set OMP_NUM_THREADS")
        f, m = self.files(cell)
        f.parent.mkdir(parents=True, exist_ok=True)
        need(shutil.disk_usage(f.parent).free > 5000000000.0, "less than 5 GB of disk space left")
        a = dict(cell.args)
        b = f.with_suffix(".bin")
        t = time.time()
        while True:
            p = subprocess.run([str(SIM), "trajectory", *(f"{k}={v}" for (k, v) in a.items()), f"out={b}"], capture_output=True, text=True)
            if p.returncode:
                raise RuntimeError(f"simulator exit {p.returncode} in {cell.key}: {p.stderr.strip()}")
            d = read_bin(b)
            late = int((d["T"] > a["cap"]).sum())
            if not late or cell.info.get("censored"):
                break
            self.log("cap reached", cell.key, f"{late} runs at {a['cap']}: not stored, repeating with twice the cap")
            b.unlink()
            a["cap"] *= 2
            need(a["cap"] <= CAP_MAX, "runs still active at the largest cap", cell.key)
        sec = time.time() - t
        schema(d, cell.args, a["cap"], cell.info.get("censored"))
        tmp = f.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **d)
        os.replace(tmp, f)
        b.unlink()
        dump(
            dict(
                args=cell.args,
                cap_used=a["cap"],
                seconds=round(sec, 2),
                threads=int(th),
                finished=now(),
                source=sha_static(SOURCE),
                binary=sha_static(SIM),
                sha256=sha(f),
            ),
            m,
        )
        self.log("cell", cell.group, cell.key, f"{sec:.1f}s")
        return self.load(cell)

    def load(self, cell):
        if cell.args is None or not self.verify(cell):
            raise Missing(cell.key)
        with np.load(self.files(cell)[0]) as z:
            d = {k: z[k] for k in z.files}
        schema(d, cell.args, json.load(open(self.files(cell)[1]))["cap_used"], cell.info.get("censored"))
        return d

    def seconds(self, cell):
        return json.load(open(self.files(cell)[1]))["seconds"]


class TimingScope(Ctx):
    """Group M of the main stage of the timing-and-scope experiment, read only. Its arguments are rebuilt with the seeds of that experiment and
    compared with the stored ones; the simulator must be the same program. TIMING_OUTPUT_DIR names another folder than timing_scope/out."""

    def __init__(self):
        self.stage = "timing_scope"
        self.S = dict(seed=5000000000, runs=dict(M=400000), sens=40000)
        self.dir = Path(os.environ.get("TIMING_OUTPUT_DIR", TIMING / "out")) / "main"
        self.raw = self.dir / "raw"

    def seed(self, group, kind, idx, j=0):
        need(group == "M" and 0 <= idx < 10000 and (0 <= j < 100), "only group M is read")
        return self.S["seed"] + KINDS[kind] * 1000000 + idx * 100 + j

    def run(self, cell):
        need(False, "the cells of the timing-and-scope experiment are read only")

    log = run


def read_bin(f):
    """Parse the output of the simulator mode trajectory written with tables=1 (format: simulator/simulator.cpp)."""
    with open(f, "rb") as h:
        head = np.fromfile(h, "<i8", 8)
        need(len(head) == 8 and head[0] == 40511, "header", f)
        _, nb, R, arms, ln, F, G, H = map(int, head)
        start = np.fromfile(h, "<i8", nb * 6)
        traj = np.fromfile(h, "<i8", nb * 2 * F * ln)
        T = np.fromfile(h, "<i4")
        need(F == 6 and len(start) == nb * 6 and (len(traj) == nb * 2 * F * ln) and (len(T) == 6 * R), "truncated output", f)
    return dict(
        head=head,
        start=start.reshape(nb, 2, 3),
        traj=traj.reshape(nb, 2, F, ln),
        **{k: T[2 * R * i : 2 * R * (i + 1)].reshape(R, 2) for (i, k) in enumerate(("T", "inner", "parts"))},
    )


def schema(d, a, cap, censored=False):
    """Internal consistency of a cell: sizes and all runs present; with series=1 also, per batch and start, that the survivors summed over the
    steps equal the summed extinction times and that the start shapes equal their batch sums."""
    nb, R, arms, H = (a["batches"], a["runs"], a["arms"], cap)
    T = d["T"]
    need(
        d["head"][1] == nb and d["head"][2] == R and (d["head"][3] == arms) and (d["head"][7] == H) and (T.shape == (R, 2)),
        "header differs from the arguments",
    )
    use = [1] if arms == 1 else [0, 1]
    need(
        (T[:, use] >= 1).all()
        and (T[:, use] <= H + bool(censored)).all()
        and (arms == 2 or (T[:, 0] == 0).all())
        and (d["start"][:, use, 0] == R // nb).all(),
        "runs missing",
    )
    if a["series"]:
        A = d["traj"]
        b = np.arange(R) % nb
        for x in use:
            need((A[:, x, 0, 0] == a["k"] * (R // nb)).all() and (A[:, x, 1, 0] == R // nb).all(), "start of the trajectory")
            need((A[:, x, 1].sum(1) == np.bincount(b, T[:, x], nb)).all(), "sum of survivors differs from the extinction times")
            need(
                all(((d["start"][:, x, j] == np.bincount(b, d[k][:, x], nb)).all() for (j, k) in ((1, "inner"), (2, "parts"))))
                and (d["parts"][:, x] >= 1).all(),
                "start shapes differ from their batch sums",
            )

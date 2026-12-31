"""Stages, random-number seeds, rules, matched adoption probabilities and the verified store of simulator results.

STAGES: seed, runs per placement of the cells of each group, and runs per placement at the other adoption probabilities: sens and gsens
(3% below and above the matched value, groups M and G), locate (coarse scan, random start only), grid (five-point grid; margin widens it on
both sides) and near (the two W cells that end with OR close to its critical point). OR_BETA is 0.85 times the critical point of OR in base.
A stored cell is a compressed array file (.npz) with a JSON record; verified cells are reused. The coarse scan (locate) keeps runs that are
still active at step CAP; any other cell is repeated with twice the limit until every run has ended, and fails beyond CAP_MAX."""

import csv, functools, hashlib, json, os, shutil, subprocess, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT.parent / "config"
SIM, SOURCE, GRAPHS = (ROOT.parent / "simulator" / "simulator", ROOT.parent / "simulator" / "simulator.cpp", ROOT / "graphs")
GROUPS = ("M", "W", "K", "S", "G", "N")
OR_BETA = 0.042534
BATCHES, CAP, CAP_MAX = (100, 131072, 1 << 22)
STAGES = {
    "main": dict(
        seed=5000000000,
        runs=dict(M=400000, W=400000, K=400000, S=200000, G=200000, N=200000),
        sens=40000,
        grid=40000,
        locate=2000,
        margin=0.005,
        near=40000,
        gsens=20000,
    ),
    "smoke": dict(
        seed=5400000000,
        runs=dict(M=200, W=200, K=200, S=200, G=200, N=200),
        sens=200,
        grid=1000,
        locate=200,
        margin=0.02,
        near=100,
        gsens=200,
    ),
    "test": dict(
        seed=5600000000,
        runs=dict(M=200, W=200, K=200, S=200, G=200, N=200),
        sens=200,
        grid=1000,
        locate=200,
        margin=0.02,
        near=100,
        gsens=200,
    ),
}
KINDS = dict(main=0, sens=1, locate=2, grid=3)


class Missing(Exception):
    """A cell or fit that has not been produced yet."""


class FitFailure(Exception):
    """An extinction time match that cannot be made; recorded, and nothing that needs it is run."""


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


@functools.lru_cache(None)
def matched_rate(setting, rule, L):
    """(adoption probability, target extinction time) of the discount experiment."""
    for r in csv.DictReader(open(CONFIG / "matched_rates.csv")):
        if (r["setting"], r["rule"], int(r["L"])) == (setting, rule, L):
            return (float(r["beta"]), float(r["target"]))
    need(False, "no matched rate", setting, rule, L)


@functools.lru_cache(None)
def fade_f(setting):
    return next(
        (
            float(r["parameter"])
            for r in csv.DictReader(open(CONFIG / "matched_rates.csv"))
            if (r["setting"], r["rule"]) == (setting, "FADE")
        )
    )


RULES = ("OR", "COIN", "XOR", "FADE", "COINP")


def rule(name, beta, setting):
    """Simulator rule string q,c,f,h,perm,beta."""
    x = {"OR": "0,0,0,0,0", "XOR": "1,0,0,0,0", "COIN": "0,0,0,0.5,0", "COINP": "0,0,0,0.5,1", "FADE": f"0,0,{fade_f(setting)},0,0"}[name]
    return f"{x},{beta:.8f}"


class Cell:
    """One simulator call. args is None when its rate is not known yet. info: labels used by the analysis."""

    def __init__(self, group, key, args, **info):
        self.group, self.key, self.args, self.info = (group, key, args, info)


class Ctx:

    def __init__(self, stage):
        need(stage in STAGES, "stage", stage)
        self.stage = stage
        self.S = STAGES[stage]
        self.dir = Path(os.environ.get("OUTPUT_DIR", ROOT / "out")) / stage
        self.raw, self.fits, self.results = (self.dir / "raw", self.dir / "fits", self.dir / "results")
        self.cache = {}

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
        """Run one simulator call unless a verified result exists. Only the coarse scan (info censored) may keep runs that reached the cap;
        any other cell is then discarded before it is stored and repeated with twice the cap (same seed, so the runs only become longer)."""
        need(cell.args is not None, "no arguments", cell.key)
        if self.verify(cell):
            return self.load(cell)
        th = os.environ.get("OMP_NUM_THREADS", "")
        need(th.isdigit() and int(th) > 0, "set OMP_NUM_THREADS")
        f, m = self.files(cell)
        f.parent.mkdir(parents=True, exist_ok=True)
        need(shutil.disk_usage(f.parent).free > 5000000000.0, "less than 5 GB of disk space left")
        a = dict(cell.args)
        extra = []
        if "graph" in a:
            g = a.pop("graph")
            need(
                json.load(open(GRAPHS / f"{g[0]}.json"))["sha256"] == g[1] == sha_static(GRAPHS / f"{g[0]}.bin"), "altered graph file", g[0]
            )
            extra = [f"graph={GRAPHS / g[0]}.bin"]
        b = f.with_suffix(".bin")
        t = time.time()
        while True:
            p = subprocess.run(
                [str(SIM), "trajectory", *(f"{k}={v}" for (k, v) in a.items()), *extra, f"out={b}"], capture_output=True, text=True
            )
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

    def fit_file(self, key):
        return self.fits / (key + ".json")

    def beta(self, key):
        """Matched rate of a finished fit, else None."""
        f = self.fit_file(key)
        return json.load(open(f))["beta"] if f.exists() else None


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

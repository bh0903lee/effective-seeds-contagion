"""python timing_scope/drive.py STAGE GROUP [--threads N]
STAGE  main, or smoke (every path with very few runs)
GROUP  M | W | K | S | G | N (see README.md). G and N need the matched rates of S.
Every simulator call is stored as a compressed array file with a JSON record; stored cells are verified and reused, so an interrupted group can
be started again.
The cell definitions in this file are also used by analyze.py."""

import argparse, json, os, signal, sys, time, traceback
import numpy as np
from common import (
    BATCHES,
    CAP,
    GROUPS,
    GRAPHS,
    OR_BETA,
    SETTINGS,
    Cell,
    Ctx,
    FitFailure,
    Missing,
    dump,
    fade_f,
    need,
    now,
    matched_rate,
    rule,
)
import graphs


def args(ctx, group, kind, idx, j, L, k, ell, gamma, rule_a, runs, M=1, arms=2, cap=CAP, series=1, switch=None, rule_b=None, graph=None):
    a = dict(
        L=L,
        k=k,
        M=M,
        runs=runs,
        batches=BATCHES,
        cap=int(cap),
        seed=ctx.seed(group, kind, idx, j),
        ell=ell,
        gamma=gamma,
        rule=rule_a,
        arms=arms,
        series=series,
    )
    if switch is not None:
        a.update(switch=switch, rule2=rule_b)
    if graph:
        a["graph"] = [graph, json.load(open(GRAPHS / f"{graph}.json"))["sha256"]]
    return a


def walk(setting):
    s = SETTINGS[setting]
    return (s["ell"], s["gamma"])


M_RULES = ("OR", "XOR", "COIN", "FADE")
MSETS = ("base", "long", "slow")
SENS = (0.97, 1.03)


def m_key(s, L, r):
    return f"M-{s}-{L}-{r}"


def m_cells(ctx, sens=True):
    out = []
    for i, (s, L, r) in enumerate(((s, L, r) for s in MSETS for L in (160, 320) for r in M_RULES)):
        b, tau = matched_rate(s, r, L)
        base = dict(L=L, k=L * L // 100)
        out.append(
            Cell(
                "M",
                m_key(s, L, r),
                args(ctx, "M", "main", i, 0, L, L * L // 100, *walk(s), rule(r, b, s), ctx.S["runs"]["M"]),
                setting=s,
                rule=r,
                tau=tau,
                beta=b,
                **base,
            )
        )
    if sens:
        for i, (s, L, r) in enumerate(((s, L, r) for s in MSETS for L in (160, 320) for r in M_RULES)):
            b, tau = matched_rate(s, r, L)
            for j, x in enumerate(SENS):
                out.append(
                    Cell(
                        "M",
                        f"sens-{s}-{L}-{r}-{j}",
                        args(ctx, "M", "sens", i, j, L, L * L // 100, *walk(s), rule(r, b * x, s), ctx.S["sens"]),
                        sens=m_key(s, L, r),
                        tau=tau,
                    )
                )
    return out


W_S = dict(base=(1, 5, 10, 20, 40, 80), slow=(1, 10, 20, 40, 80, 160))
W_S2 = dict(base=(5, 10, 20), slow=(5, 10, 20))


def w_cells(ctx):
    out = []
    L = 160
    k = 256

    def add(key, s, ra, ba, rb=None, bb=None, step=None, **info):
        out.append(
            Cell(
                "W",
                key,
                args(
                    ctx,
                    "W",
                    "main",
                    len(out),
                    0,
                    L,
                    k,
                    *walk(s),
                    rule(ra, ba, s),
                    ctx.S["near"] if (rb or ra) == "OR" and (bb or ba) == B("base", "XOR") else ctx.S["runs"]["W"],
                    switch=step,
                    rule_b=rule(rb, bb, s) if rb else None,
                ),
                setting=s,
                L=L,
                k=k,
                tau=matched_rate(s, "OR", L)[1],
                step=step,
                **info,
            )
        )

    B = lambda s, r: matched_rate(s, r, L)[0]
    for pairs, steps, kind in (((("OR", "XOR"), ("XOR", "OR")), W_S, "primary"), ((("OR", "FADE"), ("FADE", "OR")), W_S2, "secondary")):
        for s in ("base", "slow"):
            for a, b in pairs:
                for t in steps[s]:
                    add(f"W-{s}-{a}2{b}-s{t}", s, a, B(s, a), b, B(s, b), t, a=a, b=b, kind=kind)
    for r, o in (("OR", "XOR"), ("XOR", "OR")):
        add(f"W-base-{r}@{o}", "base", r, B("base", o), a=r, b=o, kind="fixed")
    for o in ("OR", "XOR"):
        for a, b in (("OR", "XOR"), ("XOR", "OR")):
            add(f"W-base-{a}2{b}-s10@{o}", "base", a, B("base", o), b, B("base", o), 10, a=a, b=b, rate=o, kind="common")
    return out


def w_control(s, r, rate=None):
    """Key of the control cell: the run that uses rule r throughout, at its own matched rate or at the rate matched for another rule."""
    return m_key(s, 160, r) if rate in (None, r) else f"W-{s}-{r}@{rate}"


LOCATE = np.linspace(0.7, 1.15, 9)
GRID = 5


def fit_cell(ctx, f, kind, j, beta):
    arms = 1 if kind == "locate" else 2
    r = ctx.S[kind]
    return Cell(
        f["group"],
        f"{kind}-{f['key']}-{j}",
        args(
            ctx,
            f["group"],
            kind,
            f["idx"],
            j,
            f["L"],
            f["k"],
            *walk(f["setting"]),
            rule(f["rule"], beta, f["setting"]),
            r,
            arms=arms,
            series=int(kind == "grid"),
            cap=round(20 * f["tau"]) if kind == "locate" else CAP,
            graph=f.get("graph"),
        ),
        beta=beta,
        tau=f["tau"],
        censored=kind == "locate",
    )


def interpolate(beta, tau, target, name=""):
    """Rate at which the extinction time equals the target: straight line in (log tau, log beta) between the two neighboring grid points."""
    x, b = (np.log(tau), np.log(beta))
    if not (np.diff(x) > 0).all():
        raise FitFailure(f"extinction time not increasing in the rate on the grid {name} {np.round(tau, 3).tolist()}")
    if not x[0] <= np.log(target) <= x[-1]:
        raise FitFailure(f"target {target:.3f} outside the grid {name} {np.round(tau, 3).tolist()}")
    return round(float(np.exp(np.interp(np.log(target), x, b))), 8)


def bracket(ctx, f, get):
    """Coarse scan upwards. Points with a run at the cap, and everything above them, are dropped. Stops one point after the target is passed."""
    B, T = ([], [])
    for j, x in enumerate(LOCATE):
        c = fit_cell(ctx, f, "locate", j, round(f["ref"] * x, 8))
        t = get(c)["T"][:, 1]
        if t.max() > c.args["cap"]:
            break
        B.append(c.info["beta"])
        T.append(t.mean())
        if len(T) > 1 and T[-2] >= f["tau"]:
            break
    if not (np.diff(T) > 0).all():
        raise FitFailure(f"extinction time not increasing in the coarse scan {f['key']} {np.round(T, 2).tolist()}")
    if len(T) < 2 or not T[0] <= f["tau"] <= T[-1]:
        raise FitFailure(f"target {f['tau']:.3f} not enclosed by the coarse scan {f['key']} {np.round(T, 2).tolist()}")
    i = max(1, int(np.searchsorted(T, f["tau"])))
    return (B[i - 1], B[i])


def match(ctx, f, get):
    """Matched rate, the grid cells and their mean extinction times of the random start. get=ctx.run simulates, get=ctx.load replays stored cells."""
    lo, hi = bracket(ctx, f, get)
    m = ctx.S["margin"]
    b = np.round(np.geomspace(lo * (1 - m), hi * (1 + m), GRID), 8)
    cells = [fit_cell(ctx, f, "grid", j, float(x)) for (j, x) in enumerate(b)]
    tau = []
    for c in cells:
        tau.append(get(c)["T"][:, 1].mean())
    return (interpolate(b, tau, f["tau"], f["key"]), cells, tau)


def fit_record(f, b, cells, tau):
    return dict(beta=b, target=f["tau"], grid=[c.key for c in cells], grid_beta=[c.info["beta"] for c in cells], grid_tau=tau, fit=f)


def check_fit(ctx, f):
    """Replay a finished fit from its stored cells; the rate, the target and the grid must equal the fit file."""
    p = ctx.fit_file(f["key"])
    need(p.exists(), "group S must finish first: missing fit", f["key"])
    need(json.load(open(p)) == json.loads(json.dumps(fit_record(f, *match(ctx, f, ctx.load)))), "fit file differs from its cells", f["key"])


def do_fit(ctx, f):
    out, bad = (ctx.fit_file(f["key"]), ctx.fits / (f["key"] + ".failed.json"))
    ctx.fits.mkdir(parents=True, exist_ok=True)
    try:
        b, cells, tau = match(ctx, f, ctx.run)
    except FitFailure as e:
        out.unlink(missing_ok=True)
        dump(dict(fit=f, error=str(e), time=now()), bad)
        ctx.log("FIT FAILED", f["key"], e)
        return False
    new = fit_record(f, b, cells, tau)
    if out.exists():
        need(json.load(open(out)) == json.loads(json.dumps(new)), "fit file differs from its cells", f["key"])
    else:
        dump(new, out)
        ctx.log("fit", f["key"], f"beta {b} target {f['tau']:.3f}")
    bad.unlink(missing_ok=True)
    return True


def k_fits(ctx):
    return [
        dict(
            group="K",
            key=f"K-{s}-{L}-COINP",
            idx=i,
            setting=s,
            L=L,
            k=L * L // 100,
            rule="COINP",
            ref=matched_rate(s, "COIN", L)[0],
            tau=matched_rate(s, "COIN", L)[1],
        )
        for (i, (s, L)) in enumerate(((s, L) for s in MSETS for L in (160, 320)))
    ]


def matched_cells(ctx, fits, **more):
    out = []
    for f in fits:
        b = ctx.beta(f["key"])
        g = f.get("graph")
        out.append(
            Cell(
                f["group"],
                f["key"],
                (
                    None
                    if b is None or f["tau"] is None
                    else args(
                        ctx,
                        f["group"],
                        "main",
                        f["idx"],
                        0,
                        f["L"],
                        f["k"],
                        *walk(f["setting"]),
                        rule(f["rule"], b, f["setting"]),
                        ctx.S["runs"][f["group"]],
                        graph=g,
                    )
                ),
                setting=f["setting"],
                L=f["L"],
                k=f["k"],
                rule=f["rule"],
                tau=f["tau"],
                beta=b,
                fit=f["key"],
                **{"graph": g} if g else {},
            )
        )
    return out


S_L = (160, 320, 640)
S_K = (64, 256, 1024)
S_RULES = ("XOR", "COIN", "FADE")


def s_key(L, k, r):
    return f"S-{L}-{k}-{r}"


def s_fixed(ctx):
    """OR and XOR, each at one fixed rate in all nine combinations of L and k. The OR cells also give the target extinction time of the matched comparison."""
    out = []
    for r, b in (("OR", OR_BETA), ("XOR", matched_rate("base", "XOR", 160)[0])):
        for L in S_L:
            for k in S_K:
                out.append(
                    Cell(
                        "S",
                        s_key(L, k, r + ("fix" if r != "OR" else "")),
                        args(ctx, "S", "main", len(out), 0, L, k, *walk("base"), rule(r, b, "base"), ctx.S["runs"]["S"]),
                        setting="base",
                        L=L,
                        k=k,
                        rule=r,
                        beta=b,
                    )
                )
    return out


def or_life(ctx, L, k):
    """Mean extinction time (and its standard error) of the random start of the OR cell; (None, None) while it is missing."""
    c = next((c for c in s_fixed(ctx) if c.key == s_key(L, k, "OR")))
    if ("or", L, k) not in ctx.cache:
        try:
            t = ctx.load(c)["T"][:, 1]
            ctx.cache["or", L, k] = (float(t.mean()), float(t.std(ddof=1) / len(t) ** 0.5))
        except Missing:
            return (None, None)
    return ctx.cache["or", L, k]


def s_fits(ctx):
    ref = lambda r, L: matched_rate("base", r, 160 if L == 160 else 320)[0]
    return [
        dict(group="S", key=s_key(L, k, r), idx=100 + i, setting="base", L=L, k=k, rule=r, ref=ref(r, L), tau=or_life(ctx, L, k)[0])
        for (i, (L, k, r)) in enumerate(((L, k, r) for L in S_L for k in S_K for r in S_RULES))
    ]


def s_matched(ctx):
    return matched_cells(ctx, s_fits(ctx))


G_M = (4, 16, 64, 256)
G_L, G_K = (320, 1024)


def g_cells(ctx, sens=True):
    out = []
    tau = or_life(ctx, G_L, G_K)[0]
    for M in G_M:
        for r in ("OR",) + S_RULES:
            b = OR_BETA if r == "OR" else ctx.beta(s_key(G_L, G_K, r))
            i = len(out)
            out.append(
                Cell(
                    "G",
                    f"G-{M}-{r}",
                    (
                        None
                        if b is None
                        else args(ctx, "G", "main", i, 0, G_L, G_K, *walk("base"), rule(r, b, "base"), ctx.S["runs"]["G"], M=M)
                    ),
                    setting="base",
                    L=G_L,
                    k=G_K,
                    M=M,
                    rule=r,
                    tau=tau,
                    beta=b,
                    fit=None if r == "OR" else s_key(G_L, G_K, r),
                )
            )
    if sens:
        for i, c in enumerate(out[:]):
            for j, x in enumerate(SENS):
                out.append(
                    Cell(
                        "G",
                        f"sens-{c.key}-{j}",
                        (
                            None
                            if c.args is None
                            else args(
                                ctx,
                                "G",
                                "sens",
                                i,
                                j,
                                G_L,
                                G_K,
                                *walk("base"),
                                rule(c.info["rule"], c.info["beta"] * x, "base"),
                                ctx.S["gsens"],
                                M=c.info["M"],
                            )
                        ),
                        sens=c.key,
                        tau=tau,
                    )
                )
    return out


N_RULES = ("OR", "XOR", "FADE")
N_TYPES = graphs.TYPES


def n_fits(ctx):
    tau = or_life(ctx, 160, 256)[0]
    ref = lambda r: OR_BETA if r == "OR" else matched_rate("base", r, 160)[0]
    return [
        dict(group="N", key=f"N-{g}-{r}", idx=100 + i, setting="base", L=160, k=256, rule=r, ref=ref(r), tau=tau, graph=g)
        for (i, (g, r)) in enumerate(((g, r) for g in N_TYPES[1:] for r in N_RULES))
    ]


def n_cells(ctx):
    out = []
    tau = or_life(ctx, 160, 256)[0]
    for i, r in enumerate(N_RULES):
        b = OR_BETA if r == "OR" else ctx.beta(s_key(160, 256, r))
        out.append(
            Cell(
                "N",
                f"N-torus-{r}",
                None if b is None else args(ctx, "N", "main", i, 0, 160, 256, *walk("base"), rule(r, b, "base"), ctx.S["runs"]["N"]),
                setting="base",
                L=160,
                k=256,
                rule=r,
                tau=tau,
                beta=b,
                graph="torus",
                fit=None if r == "OR" else s_key(160, 256, r),
            )
        )
    return out + matched_cells(ctx, n_fits(ctx))


def progress(ctx, group, state, done=0, total=0, **x):
    dump(
        dict(stage=ctx.stage, group=group, state=state, done=done, total=total, time=now(), pid=os.getpid(), **x),
        ctx.dir / f"progress-{group}.json",
    )


def simulate(ctx, group, cells, done, total):
    for c in cells:
        progress(ctx, group, "running", done, total, current=c.key)
        ctx.run(c)
        done += 1
    return done


def run_group(ctx, g):
    """Main cells and fits of one group. A failed fit is recorded and the independent cells continue; the group then ends with an error."""
    ctx.dir.mkdir(parents=True, exist_ok=True)
    n = 0
    failed = []
    first = {"M": m_cells, "W": w_cells, "S": s_fixed, "G": g_cells}.get(g, lambda c: [])
    if g in "GN":
        L, k = (G_L, G_K) if g == "G" else (160, 256)
        need(or_life(ctx, L, k)[0], "group S must finish first: missing", s_key(L, k, "OR"))
        for f in s_fits(ctx):
            if (f["L"], f["k"]) == (L, k):
                check_fit(ctx, f)
    if g == "N":
        graphs.build(GRAPHS)
    fits = {"K": k_fits, "S": s_fits, "N": n_fits}.get(g, lambda c: [])
    a = first(ctx)
    total = len(a) + 2 * {"K": 6, "S": 27, "N": 9}.get(g, 0) + 3 * (g == "N")
    n = simulate(ctx, g, a, n, total)
    todo = fits(ctx)
    cells = {"K": lambda: matched_cells(ctx, k_fits(ctx)), "S": lambda: s_matched(ctx), "N": lambda: n_cells(ctx)}.get(g, lambda: [])
    if g == "N":
        n = simulate(ctx, g, n_cells(ctx)[:3], n, total)
    for f in todo:
        progress(ctx, g, "running", n, total, current="fit " + f["key"])
        if not do_fit(ctx, f):
            failed.append(f["key"])
            continue
        n += 1
        n = simulate(ctx, g, [c for c in cells() if c.key == f["key"]], n, total)
    if failed:
        raise FitFailure("matching failed for " + ", ".join(failed))
    return (n, total)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["smoke", "main"])
    p.add_argument("step", choices=[*GROUPS])
    p.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", os.cpu_count())))
    a = p.parse_args()
    need(a.threads >= 1, "threads")
    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    ctx = Ctx(a.stage)
    t = time.time()
    signal.signal(signal.SIGTERM, lambda *x: sys.exit(143))
    try:
        ctx.log("start", a.step, "threads", a.threads)
        n, total = run_group(ctx, a.step)
        progress(ctx, a.step, "done", n, total, seconds=round(time.time() - t))
        ctx.log("done", a.step, f"{time.time() - t:.0f}s")
    except BaseException as e:
        ctx.log("FAILED", a.step, type(e).__name__, e)
        progress(ctx, a.step, "failed", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()

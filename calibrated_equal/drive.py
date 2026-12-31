"""python calibrated_equal/drive.py STAGE GROUP [--threads N]
STAGE  main, or smoke (every path with very few runs)
GROUP  E | D (see README.md)
Every simulator call is stored as a compressed array file with a JSON record; stored cells are verified and reused, so an interrupted group can
be started again.
The cell definitions in this file are also used by analyze.py."""

import argparse, json, os, signal, sys, time, traceback
from common import BATCHES, CAP, GROUPS, SETTINGS, Cell, Ctx, dump, need, now, matched_rate, rule

MSETS = ("base", "long", "slow")
SIZES = (160, 320)
SENS = (0.97, 1.03)


def args(ctx, group, kind, idx, j, L, setting, rule_a, runs, cap=CAP, switch=None, rule_b=None, fixed=0):
    s = SETTINGS[setting]
    a = dict(
        L=L,
        k=L * L // 100,
        M=1,
        runs=runs,
        batches=BATCHES,
        cap=int(cap),
        seed=ctx.seed(group, kind, idx, j),
        ell=s["ell"],
        gamma=s["gamma"],
        rule=rule_a,
        arms=2,
        series=1,
    )
    if switch is not None:
        a.update(switch=switch, rule2=rule_b)
    if fixed:
        a["fixed"] = 1
    return a


def matched(ctx, group, rules, prefix):
    """Extinction-time-matched cells of the given rules (adoption probabilities and targets from config/matched_rates.csv) and their two neighboring rates."""
    out, sens = ([], [])
    for i, (s, L, r) in enumerate(((s, L, r) for s in MSETS for L in SIZES for r in rules)):
        b, tau = matched_rate(s, r, L)
        key = f"{prefix}-{s}-{L}-{r}"
        out.append(
            Cell(
                group,
                key,
                args(ctx, group, "main", i, 0, L, s, rule(r, b, s), ctx.S["runs"][group]),
                setting=s,
                L=L,
                k=L * L // 100,
                rule=r,
                tau=tau,
                beta=b,
            )
        )
        for j, x in enumerate(SENS):
            sens.append(
                Cell(
                    group,
                    f"sens-{s}-{L}-{r}-{j}",
                    args(ctx, group, "sens", i, j, L, s, rule(r, b * x, s), ctx.S["sens"]),
                    sens=key,
                    tau=tau,
                    k=L * L // 100,
                )
            )
    return out + sens


M_RULES = ("OR", "XOR", "COIN", "FADE")


def m_cells(old):
    return matched(old, "M", M_RULES, "M")


D_RULES = ("FADEd", "COINd", "COINt")


def d_cells(ctx):
    return matched(ctx, "D", D_RULES, "D")


def key_of(setting, L, r):
    return f"{('M' if r in M_RULES else 'D')}-{setting}-{L}-{r}"


E_RULES = ("XOR", "COIN", "FADE", "LOSS")


def e_cells(ctx):
    out = []
    for i, (s, L, r) in enumerate(((s, L, r) for s in MSETS for L in SIZES for r in E_RULES)):
        b, tau = matched_rate(s, "OR", L)
        out.append(
            Cell(
                "E",
                f"E-{s}-{L}-{r}",
                args(ctx, "E", "main", i, 0, L, s, rule(r, b, s), ctx.S["runs"]["E"]),
                setting=s,
                L=L,
                k=L * L // 100,
                rule=r,
                tau=tau,
                beta=b,
            )
        )
    return out


CELLS = dict(D=d_cells, E=e_cells)
ORDER = ("E", "D")


def progress(ctx, group, state, done=0, total=0, **x):
    dump(
        dict(stage=ctx.stage, group=group, state=state, done=done, total=total, time=now(), pid=os.getpid(), **x),
        ctx.dir / f"progress-{group}.json",
    )


def run_group(ctx, g):
    cells = CELLS[g](ctx)
    for n, c in enumerate(cells):
        progress(ctx, g, "running", n, len(cells), current=c.key)
        ctx.run(c)
    return len(cells)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["smoke", "main"])
    p.add_argument("step", choices=list(CELLS))
    p.add_argument("--threads", type=int, default=os.cpu_count())
    a = p.parse_args()
    need(a.threads >= 1, "threads")
    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    ctx = Ctx(a.stage)
    t = time.time()
    signal.signal(signal.SIGTERM, lambda *x: sys.exit(143))
    try:
        ctx.log("start", a.step, "threads", a.threads)
        n = run_group(ctx, a.step)
        progress(ctx, a.step, "done", n, n, seconds=round(time.time() - t))
        ctx.log("done", a.step, f"{time.time() - t:.0f}s")
    except BaseException as e:
        ctx.log("FAILED", a.step, type(e).__name__, e)
        progress(ctx, a.step, "failed", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()

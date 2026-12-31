"""python calibrated_equal/analyze.py STAGE   -> calibrated_equal/out/STAGE/results/*.csv (can be run at any time)
The estimators, the resampling and the matching allowance are those of timing_scope/analyze.py; the cells M-* are the cells of group M of
the timing-and-scope experiment, read only. A result whose cells are not all finished is written with status "incomplete": it keeps
its labels and design values (in E_contrasts also the distances and the interpolated value) but has no estimates, so select rows by status. The readings of shares describe where an interval lies.
Notation: arm 0 = C (clustered), arm 1 = R (random); n = mean active sites per run, S(t) = P(T>t), all sums over runs."""

import hashlib, sys
import numpy as np, pandas as pd
from scipy import stats
import drive as D
from common import Ctx, Missing, TimingScope, critical, need, main_y, matched_rate

NBOOT = 2000
ALPHA = 0.05
WINDOWS = dict(main=(0.4, 0.8), early=(0.3, 0.6), late=(0.6, 1.0))
FAMILY = dict(D=24, T=48, E=24)
PAIRS = (("XOR", "FADEd"), ("XOR", "COINd"), ("XOR", "FADE"), ("XOR", "COINt"))
EXPECT = dict(FADEd=1, COINd=1, FADE=-1, COINt=-1)
INNER = (("FADEd", "FADE"), ("COINd", "COINt"))
ZP = stats.norm.ppf(1 - ALPHA / 2)
POINT = "pointwise 95%"


def many(n):
    return f"simultaneous 95%, {n} comparisons"


def zcrit(group):
    return stats.norm.ppf(1 - ALPHA / 2 / FAMILY[group])


quiet = lambda: np.errstate(divide="ignore", invalid="ignore", over="ignore")


def window(tau, w):
    a, b = WINDOWS[w]
    return np.arange(int(np.ceil(a * tau)), int(np.floor(b * tau)) + 1)


def pos(x):
    return np.where(np.asarray(x) > 0, x, np.nan)


def fall(n, t):
    """Decay rate: minus the least-squares slope of ln n over the steps t."""
    c = t - t.mean()
    return -(np.log(pos(n[..., t])) * c).sum(-1) / (c * c).sum()


def shift_terms(SC, SR, dT, d, t0):
    """dT = early + shift - leftover, exactly: early = sum_{t<t0}(S_R-S_C); shift = the sum of S_R over the d steps from t0 (last step in
    proportion); leftover = sum_{t>=t0}[S_C(t)-S_R(t+d)] with S_R linear between steps."""
    z = np.zeros(SR.shape[:-1] + (1,))
    cum = np.concatenate([z, np.cumsum(SR, -1)], -1)
    cdf = np.concatenate([z, np.cumsum(SR - SC, -1)], -1)
    m = SR.shape[-1]
    ok = np.isfinite(d) & (np.asarray(d) >= 0) & np.isfinite(t0)
    dd = np.where(ok, d, 0.0)
    a = np.where(ok, t0, 0).astype(int)
    take = lambda c, j: np.take_along_axis(c, np.minimum(j, m)[..., None], -1)[..., 0]
    k = np.floor(dd).astype(int)
    early = take(cdf, a)
    shift = (
        take(cum, a + k)
        - take(cum, a)
        + (dd - k) * np.where(a + k < m, np.take_along_axis(SR, np.minimum(a + k, m - 1)[..., None], -1)[..., 0], 0.0)
    )
    f = lambda x: np.where(ok, x, np.nan)
    return (f(early), f(shift), f(early + shift - dT))


def leftover_direct(SC, SR, d, t0):
    """The same leftover summed step by step (one trajectory), both survival curves being 0 beyond their record."""
    if not (np.isfinite(d) and d >= 0 and np.isfinite(t0)):
        return np.nan
    t = np.arange(int(t0), len(SC))
    i = int(np.floor(d))
    f = d - i
    R = np.r_[SR, np.zeros(i + 2)]
    return float((SC[t] - (1 - f) * R[t + i] - f * R[t + i + 1]).sum())


def settle(lr, value, end):
    """First step from which |ln(n_R/n_C) - its window value| stays within 0.05 up to step end; nan if it does not at step end."""
    out = ~(abs(lr[..., : end + 1] - np.asarray(value)[..., None]) <= 0.05)
    last = np.where(out.any(-1), end - np.argmax(out[..., ::-1], -1), -1)
    return np.where(last >= end, np.nan, last + 1.0)


def estimate(n, S, mu, tau, end):
    """n, S: (...,2,t); mu: (...,2) mean extinction times. tau: the common target extinction time that fixes the windows."""
    e = {}
    with quiet():
        nC, nR, SC, SR = (n[..., 0, :], n[..., 1, :], S[..., 0, :], S[..., 1, :])
        TC, TR = (mu[..., 0], mu[..., 1])
        dT = TR - TC
        e.update(TC=TC, TR=TR, dT=dT, y=1 - TC / TR)
        e["lny"] = np.log(pos(e["y"]))
        e["ltau"] = np.log(TR)
        for w in WINDOWS:
            t = window(tau, w)
            need(len(t) > 3 and t[-1] < n.shape[-1], "window outside the record")
            p = "" if w == "main" else w + "_"
            lB = np.log(pos(nR[..., t].sum(-1))) - np.log(pos(nC[..., t].sum(-1)))
            lam = fall(nR, t)
            d = lB / pos(lam)
            e.update(
                {
                    p + "lB": lB,
                    p + "B": np.exp(-lB),
                    p + "lam": lam,
                    p + "lamC": fall(nC, t),
                    p + "shift": d,
                    p + "pred_y": d / TR,
                    p + "pred_over_obs": np.where(dT > 0, d / dT, np.nan),
                }
            )
            q = max(1, len(t) // 4)
            r = lambda u: np.log(pos(nC[..., u].sum(-1))) - np.log(pos(nR[..., u].sum(-1)))
            e[p + "flat"] = r(t[-q:]) - r(t[:q])
            e[p + "lam_gap"] = e[p + "lamC"] - lam
        e["lamdT"] = e["lam"] * dT
        e["llB"] = np.log(pos(e["lB"]))
        e["llam"] = np.log(pos(e["lam"]))
        e["log_rest"] = e["lny"] - (e["llB"] - e["llam"] - e["ltau"])
        t0 = np.full(np.shape(dT), float(window(tau, "main")[0]))
        (e["early_term"], e["shift_term"], e["leftover"]) = shift_terms(SC, SR, dT, e["shift"], t0)
        lr = np.log(pos(nR)) - np.log(pos(nC))
        e["t_amp"] = settle(lr, e["lB"], end)
        e["t_amp_window"] = settle(lr, e["lB"], window(tau, "main")[-1])
        (e["early_term_amp"], e["shift_term_amp"], e["leftover_amp"]) = shift_terms(SC, SR, dT, e["shift"], e["t_amp"])
        c = np.cumsum(SR - SC, -1)
        for q in (10, 50, 90):
            hit = c >= q / 100 * dT[..., None]
            e[f"t_life{q}"] = np.where(hit.any(-1) & (dT > 0), np.argmax(hit, -1) + 1.0, np.nan)
    return e


class Cell:
    """Estimates of one simulator cell with 2,000 resamples of its 100 batches (a batch keeps its C and R runs and all statistics together)."""

    def __init__(self, ctx, c, boot=True):
        d = ctx.load(c)
        self.c = c
        self.tau = c.info["tau"]
        need(self.tau, "target missing")
        A = d["traj"].astype(float)
        nb, self.R = (A.shape[0], len(d["T"]))
        self.T = d["T"]
        b = np.arange(self.R) % nb
        self.Tsum = np.stack([np.bincount(b, d["T"][:, x], nb) for x in (0, 1)], 1)
        self.A = A
        self.start = d["start"]
        self.key = c.key
        pad = max(0, int(np.ceil(self.tau)) + 3 - A.shape[-1])
        if pad:
            self.A = A = np.concatenate([A, np.zeros(A.shape[:-1] + (pad,))], -1)
        self.near = bool(A[:, 1, 1, int(4 * self.tau)].sum() > 0.01 * self.R) if A.shape[-1] > int(4 * self.tau) else False
        self.cut = A.shape[-1]
        n = A[:, :, 0].sum(0) / self.R
        self.n = n
        self.S = A[:, :, 1].sum(0) / self.R
        self.u, self.arr, self.succ, self.reached = (A[:, :, j].sum(0) / self.R for j in (2, 3, 4, 5))
        self.boot = {}
        lo = window(self.tau, "main")[-1]
        self.end = lo
        if boot:
            rng = np.random.Generator(np.random.PCG64(int(hashlib.sha256(c.key.encode()).hexdigest()[:12], 16)))
            W = rng.multinomial(nb, np.full(nb, 1 / nb), NBOOT).astype(float)
            mix = lambda j: np.stack([W @ A[:, x, j, : self.cut] for x in (0, 1)], 1) / self.R
            bn, bS = (mix(0), mix(1))
            with quiet():
                lr = np.log(pos(bn[:, 1])) - np.log(pos(bn[:, 0]))
                good = np.isfinite(lr).all(0)
                sd = np.where(good, np.where(good, lr, 0).std(0), np.inf)
            with quiet():
                bg = np.log1p(mix(2) / pos(bn))
                gr = np.cumsum(bg[:, 1] - bg[:, 0], -1)
                self.growth_se = np.r_[0, np.where(np.isfinite(gr).all(0), np.where(np.isfinite(gr), gr, 0).std(0), np.nan)[:-1]]
            self.lr_se = sd
            self.cum_se = np.cumsum(bS[:, 1] - bS[:, 0], -1).std(0)
            bad = np.flatnonzero(sd[lo:] > 0.05 / 3)
            self.end = int(lo + (bad[0] - 1 if len(bad) else len(sd) - 1 - lo))
            self.end = max(self.end, lo)
            self.bl = lr if c.group in "MD" else None
            self.bd = np.cumsum(bS[:, 1] - bS[:, 0], -1) if self.bl is not None else None
            self.boot = estimate(bn, bS, W @ self.Tsum / self.R, self.tau, self.end)
        self.p = {k: float(v) for (k, v) in estimate(n, self.S, self.Tsum.sum(0) / self.R, self.tau, self.end).items()}
        self.se = {k: spread(v) for (k, v) in self.boot.items()}
        p = self.p
        for sfx, t0 in (("", window(self.tau, "main")[0]), ("_amp", p["t_amp"])):
            x = leftover_direct(self.S[0], self.S[1], p["shift"], t0)
            need(
                np.isnan(x) == np.isnan(p["leftover" + sfx]) and (np.isnan(x) or abs(x - p["leftover" + sfx]) < 1e-07 * max(1, p["TR"])),
                "step-by-step leftover differs from the identity",
                c.key,
                x,
                p["leftover" + sfx],
            )
        with quiet():
            lr = np.log(pos(n[1])) - np.log(pos(n[0]))
        last = int(np.flatnonzero(np.isfinite(lr))[-1])
        p["t_amp_full"] = float(settle(lr, p["lB"], last))
        self.last_ratio = last
        k = c.info["k"] if "k" in c.info else c.args["k"]
        s = self.start.sum(0)
        self.inner = s[:, 1] / (8 * k * self.R)
        self.parts = s[:, 2] / self.R

    def flags(self):
        f = []
        if not self.p["lB"] > 0:
            f.append("B>=1 or undefined")
        if not self.p["y"] > 0:
            f.append("y<=0")
        w = window(self.tau, "main")
        for i, k in enumerate("CR"):
            if not (self.n[i, w] > 0).all():
                f.append(f"no active {k} run at the end of the window")
        if not self.p["lam"] > 0:
            f.append("lambda_R undefined or not positive")
        if not self.p["lamC"] > 0:
            f.append("lambda_C undefined or not positive")
        if self.near:
            f.append("long lives (more than 1% of the R runs alive after four target extinction times)")
        if not np.isfinite(self.p["t_amp"]):
            f.append("amplitude ratio not settled")
        if (self.c.info.get("step") or 0) > window(self.tau, "main")[0]:
            f.append("switch inside the window")
        return "; ".join(f)


def spread(v):
    """Standard error from the resamples; nan if more than 1% of them are undefined."""
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    return float(v[ok].std(ddof=1)) if ok.mean() >= 0.99 else np.nan


def series(x, length=None):
    """Step-by-step record. ln(n_R/n_C) = growth + recovery exactly, where growth is the sum of ln{[1+u_R/n_R]/[1+u_C/n_C]} and recovery
    collects the sampling deviation of the recoveries from their expectation (it vanishes as the number of runs grows)."""
    pad = lambda v: v if length is None else np.concatenate([v, np.zeros(v.shape[:-1] + (length - v.shape[-1],))], -1)
    n, S, u, arr, succ, got = map(pad, (x.n, x.S, x.u, x.arr, x.succ, x.reached))
    m = n.shape[-1]
    t = np.arange(m)
    R = x.R
    f = lambda s: np.r_[s, np.full(max(0, m - len(s)), np.nan)][:m]
    with quiet():
        lr = np.log(pos(n[1])) - np.log(pos(n[0]))
        g = np.log1p(u / pos(n))
        growth = np.r_[0, np.cumsum(g[1] - g[0])[:-1]]
        keep = np.log(pos(n[:, 1:]) / pos(n + u)[:, :-1])
        rec = np.r_[0, np.cumsum(keep[1] - keep[0])]
        a = -np.log1p(-S) / pos(n)
        a = np.where((S * R >= 100) & ((1 - S) * R >= 100), a, np.nan)
        d = x.p["shift"]
        shifted = np.interp(t + d, np.arange(m + 1), np.r_[S[1], 0.0]) if np.isfinite(d) else np.full(m, np.nan)
        out = dict(
            t=t,
            n_C=n[0],
            n_R=n[1],
            S_C=S[0],
            S_R=S[1],
            ln_nR_over_nC=lr,
            ln_nR_over_nC_se=np.where(np.isfinite(f(x.lr_se)), f(x.lr_se), np.nan),
            growth_se=f(x.growth_se),
            growth=np.where(np.isfinite(lr), growth, np.nan),
            recovery=np.where(np.isfinite(lr), rec, np.nan),
            dT_so_far=np.r_[0, np.cumsum(S[1] - S[0])[:-1]],
            dT_so_far_se=np.r_[0, f(x.cum_se)[:-1]],
            shift_leftover=S[0] - shifted,
            extinction_exponent_C=a[0],
            extinction_exponent_R=a[1],
        )
        for i, k in enumerate("CR"):
            out.update(
                {
                    f"new_{k}": u[i],
                    f"contaminated_arrivals_{k}": arr[i],
                    f"sites_reached_{k}": got[i],
                    f"repeat_arrivals_{k}": arr[i] - got[i],
                    f"repeat_adoptions_{k}": succ[i] - u[i],
                }
            )
    return pd.DataFrame(out)


def slope(x, y, x0):
    """Largest absolute two-point slope among the intervals next to x0."""
    o = np.argsort(x)
    x, y = (np.asarray(x, float)[o], np.asarray(y, float)[o])
    need((np.diff(x) > 0).all(), "tied extinction times")
    s = abs(np.diff(y) / np.diff(x))
    i = np.clip(np.searchsorted(x, x0), 1, len(x) - 1)
    return float(s[max(0, i - 2) : i + 1].max())


def classify(low, high, names=("same direction", "opposite direction")):
    if not (np.isfinite(low) and np.isfinite(high)):
        return "undefined"
    return names[0] if low > 0 else names[1] if high < 0 else "not detected"


UNIT = dict(
    TC="steps",
    TR="steps",
    dT="steps",
    y="fraction of E[T_R]",
    lny="natural log of y",
    lB="natural log",
    lam="per step",
    lamdT="natural log",
)


def scales(name, d, low, high):
    """The same difference on the scale used in the text."""
    if name == "y":
        return dict(difference_pp=100 * d, se_pp=np.nan, low_pp=100 * low, high_pp=100 * high)
    if name == "lny":
        return dict(ratio_a_over_b=np.exp(d), ratio_low=np.exp(low), ratio_high=np.exp(high))
    return {}


RAW = ("TC", "TR", "dT", "y")


class Book:
    """Lazy access to the cells of a stage and to the cells of group M of the timing-and-scope experiment."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.old = TimingScope()
        self.cells = {}
        self.sens = {}
        self.memo = {}
        self.slopes = {}
        for home, group in ((self.old, D.m_cells(self.old)), (ctx, D.d_cells(ctx)), (ctx, D.e_cells(ctx))):
            for c in group:
                c.home = home
                need(c.key not in self.cells, "duplicate key", c.key)
                if "sens" in c.info:
                    self.sens.setdefault(c.info["sens"], []).append(c)
                else:
                    self.cells[c.key] = c

    def get(self, key):
        """Cell estimates, or None if the cell is missing."""
        if key not in self.memo:
            c = self.cells[key]
            try:
                self.memo[key] = Cell(c.home, c)
            except Missing:
                self.memo[key] = None
        return self.memo[key]

    def sensitivity(self, key):
        """Absolute slopes d(y, ln y, ln(1/B))/d ln(extinction time) next to the target, from the neighboring rates of the same rule."""
        if key not in self.slopes:
            pts = [Cell(c.home, c, False).p for c in self.sens[key]] + [self.get(key).p]
            x = [p["ltau"] for p in pts]
            self.slopes[key] = {k: slope(x, [p[k] for p in pts], np.log(self.cells[key].info["tau"])) for k in ("y", "lny", "lB")}
        return self.slopes[key]

    def allowance(self, x, name, z):
        """Extinction-time-matching error of an estimate: sensitivity x (|remaining mismatch| + z x its standard error)."""
        return float(self.sensitivity(x.key)[name] * (abs(np.log(x.p["TR"] / x.tau)) + z * x.se["TR"] / x.p["TR"]))

    def compare(self, a, b, name, z, ratio=False, allow=True, names=None, family=None, role="primary", use=True, **label):
        """x_a - x_b with interval z x SE + allowances (z only for a comparison of a family, otherwise the pointwise quantile, also in the allowance), in the unit of the quantity (column unit). For y the columns ..._pp repeat the
        difference in percentage points; for ln y (ratio=True) the columns ratio... give y_a/y_b. use=False: raw values only, no class."""
        z = z if family else ZP
        use = use and bool(family)
        row = dict(
            label,
            a=a,
            b=b,
            quantity=name,
            unit=UNIT.get(name, ""),
            interval=many(family) if family else POINT,
            role=role if family else "raw scale, not classified",
            family=family,
        )
        A, B = (self.get(a), self.get(b))
        if A is not None and B is not None and allow:
            try:
                al = self.allowance(A, name, z) + self.allowance(B, name, z)
            except Missing:
                A = None
        else:
            al = 0.0
        if A is None or B is None:
            return dict(row, status="incomplete")
        d = A.p[name] - B.p[name]
        se = spread(A.boot[name] - B.boot[name]) if np.isfinite(A.se[name] + B.se[name]) else np.nan
        h = z * se + al
        out = dict(
            row,
            status="complete",
            value_a=A.p[name],
            value_b=B.p[name],
            difference=d,
            se=se,
            allowance=al,
            z=z,
            low=d - h,
            high=d + h,
            classification=classify(d - h, d + h, names or ("same direction", "opposite direction")) if use else "not used",
        )
        out.update(scales(name, d, d - h, d + h))
        if name == "y":
            out["se_pp"] = 100 * se
        return out


def frame(rows):
    return pd.DataFrame(rows)


def reach(D, final, share, end):
    """Steps after which D(t), a difference that starts at 0, first reaches share x final, linearly between steps (last axis: t). nan if not by end."""
    D = D[..., : end + 1]
    f = np.asarray(final, float)[..., None]
    sg = np.sign(f)
    v = D * sg
    g = share * abs(f)
    with quiet():
        hit = v >= g
    i = np.argmax(hit, -1)
    ok = hit.any(-1) & np.isfinite(f[..., 0]) & (f[..., 0] != 0)
    j = np.maximum(i - 1, 0)
    take = lambda k: np.take_along_axis(v, k[..., None], -1)[..., 0]
    with quiet():
        step = take(i) - take(j)
        w = np.where((i > 0) & (step > 0), (g[..., 0] - take(j)) / step, 1.0)
    return np.where(ok, np.where(i > 0, j + w, 0.0), np.nan)


def middle95(v):
    return np.percentile(v, [2.5, 97.5])


STEPS = [f"first_step_{p}pct{x}" for p in (50, 90) for x in ("", "_low", "_high", "_se")] + [
    "largest_share",
    "largest_share_se",
    "largest_share_step",
    "largest_share_step_se",
]


def formation(K, rows, **label):
    """Course of the difference between two rules, as a share of its final value. rows: the two classified comparisons of the pair from the comparison
    table (ln(1/B), role primary, and ln y, role replication); their classification, matching allowance included, is taken over unchanged.
    amplitude  D(t) = ln(n_R/n_C)_a - ln(n_R/n_C)_b from the observed mean numbers of active sites, each log ratio being the accumulated growth
               plus the recovery residual of series(); final value: the difference of ln(1/B), each the log of a ratio of sums over the
               window, so the share need not be 1 at any single step
    effect     D(t) = running sum of (S_R-S_C)/E[T_R] of a minus that of b; final value: the difference of y
    first_step_50pct, first_step_90pct: the step at which D(t) FIRST reaches that share, with pointwise 95% resampling percentiles (each resample
    uses its own final value). D(t) need not be monotone and can overshoot, so this is not the step at which the difference is settled.
    largest_share: the largest D(t)/final (amplitude: up to the end of the window) and its
    step; its error is that of the share at this step, the error of the step is the standard deviation of the step of the largest share over the resamples. A maximum picked from noisy values is biased upwards.
    Rows whose difference is not detected get no steps ("not interpreted")."""
    out = []
    for c in rows:
        q = "lB" if c["quantity"] == "lB" else "y"
        a, b = (c["a"], c["b"])
        row = dict(label, a=a, b=b, quantity=q, interval=POINT, course="amplitude: ln(1/B)" if q == "lB" else "effect: y")
        if c["status"] != "complete":
            out.append(dict(row, status="incomplete"))
            continue
        A, B = (K.get(a), K.get(b))
        final = A.p[q] - B.p[q]
        row.update(status="complete", final=final, final_se=spread(A.boot[q] - B.boot[q]), final_classification=c["classification"])
        if c["classification"] in ("not detected", "undefined", "not used"):
            out.append(dict(row, reading="not interpreted", **{k: np.nan for k in STEPS}))
            continue
        bf = A.boot[q] - B.boot[q]
        m = max(A.bl.shape[-1], B.bl.shape[-1])
        if q == "lB":
            end = min(A.end, B.end, A.bl.shape[-1] - 1, B.bl.shape[-1] - 1)
            top = min(end, int(window(A.tau, "main")[-1]))
            pt = lambda X: np.log(pos(X.n[1])) - np.log(pos(X.n[0]))
            with quiet():
                D_ = pt(A)[: end + 1] - pt(B)[: end + 1]
                BD = A.bl[:, : end + 1] - B.bl[:, : end + 1]
        else:
            end = top = m
            pad = lambda v: np.concatenate([np.zeros(v.shape[:-1] + (1,)), v, np.repeat(v[..., -1:], m - v.shape[-1], -1)], -1)
            pt = lambda X: pad(np.cumsum(X.S[1] - X.S[0])[None, : X.bd.shape[-1]])[0] / X.p["TR"]
            D_ = pt(A) - pt(B)
            BD = pad(A.bd) / A.boot["TR"][:, None] - pad(B.bd) / B.boot["TR"][:, None]
        r = dict(row, reading="first passage, not settling", searched_to_step=end, largest_share_searched_to_step=top)
        for p in (50, 90):
            v = reach(BD, bf, p / 100, end)
            ok = np.isfinite(v)
            n = f"first_step_{p}pct"
            r[n] = float(reach(D_, final, p / 100, end))
            good = ok.mean() >= 0.95
            (r[n + "_low"], r[n + "_high"]) = middle95(v[ok]) if good else (np.nan, np.nan)
            r[n + "_se"] = float(v[ok].std(ddof=1)) if good else np.nan
            r[n + "_undefined_share"] = 1 - ok.mean()
        with quiet():
            share = D_[: top + 1] / final
            bs = BD[:, : top + 1] / bf[:, None]
        k = int(np.nanargmax(share))
        full = np.isfinite(bs).all(1)
        r.update(
            largest_share=float(share[k]),
            largest_share_se=spread(bs[:, k]),
            largest_share_step=k,
            largest_share_step_se=float(np.argmax(bs[full], 1).std(ddof=1)) if full.mean() >= 0.95 else np.nan,
        )
        out.append(r)
    return out


def reading(low, high):
    """Where the interval of a share of the final value lies. A description, not a test."""
    if not (np.isfinite(low) and np.isfinite(high)):
        return "undefined"
    name = lambda x: (
        "other sign"
        if x < 0
        else "below 50%" if x < 0.5 else "50-90%" if x < 0.9 else "within 10% of the final value" if x <= 1.1 else "above 110%"
    )
    a, b = (name(low), name(high))
    return a if a == b else f"{a} to {b}"


def names(sign):
    return ("same direction", "opposite direction") if sign > 0 else ("opposite direction", "same direction")


def also_measured(setting, L, b, q):
    """Where the same comparison is also measured."""
    if q == "lny":
        return "simulations of the discounting rules (same rules and adoption probabilities, 800,000 runs)"
    if b == "FADE":
        return "group M (these cells)"
    return "none; nearly the comparison XOR-COIN of group M" if setting == "long" and b == "COINd" else "none"


class Course:
    """Logarithm of the ratio and its two parts, and the accumulated y, of one matched cell: point values and resamples, values after t steps."""

    def __init__(self, x):
        m = x.bl.shape[-1]
        self.m = m
        pad = lambda v: np.concatenate([np.zeros(v.shape[:-1] + (1,)), v], -1)
        with quiet():
            self.n = np.log(pos(x.n[:, :m]))
        self.lr = self.n[1] - self.n[0]
        self.b = x.bl
        self.y = pad(np.cumsum(x.S[1] - x.S[0])) / x.p["TR"]
        self.yb = pad(x.bd) / x.boot["TR"][:, None]
        self.end = x.end
        self.lived = pad(np.cumsum(x.S, -1)) / x.p["TR"]
        need(
            abs(self.y[-1] - x.p["y"]) < 1e-09 and np.allclose(self.yb[:, -1], x.boot["y"], atol=1e-09),
            "the accumulated effect does not end at y",
            x.key,
        )


def interval(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    return tuple(map(float, middle95(v[ok]))) if ok.mean() >= 0.99 else (np.nan, np.nan)


FIXED = dict(base=10, long=10, slow=20)


def course_steps(setting, tau):
    w = window(tau, "main")
    return (
        sorted(
            {
                *range(1, 41 if setting == "slow" else 21),
                *((60, 80) if setting == "slow" else (30, 40)),
                int(w[0]),
                int(w[len(w) // 2]),
                int(w[-1]),
            }
        ),
        int(w[0]),
        int(w[-1]),
    )


def group_D(K):
    z, zt = (zcrit("D"), zcrit("T"))
    out, logs, form, rows, main = ([], [], [], [], [])
    for s in D.MSETS:
        for L in D.SIZES:
            for a, b in PAIRS + INNER:
                ka, kb = (D.key_of(s, L, a), D.key_of(s, L, b))
                first = (a, b) in PAIRS
                lab = dict(setting=s, L=L, pair=f"{a}-{b}")
                pr = []
                if first:
                    for q, role in (("lB", "primary"), ("lny", "replication")):
                        r = K.compare(
                            ka,
                            kb,
                            q,
                            z,
                            ratio=q == "lny",
                            family=24,
                            role=role,
                            names=names(EXPECT[b]),
                            also_measured=also_measured(s, L, b, q),
                            **lab,
                        )
                        pr.append(r)
                        out.append(r)
                    for q in RAW:
                        out.append(K.compare(ka, kb, q, z, allow=q == "y", also_measured="", **lab))
                    form += formation(K, pr, **lab)
                else:
                    for q in ("lB", "lny"):
                        r = dict(K.compare(ka, kb, q, z, ratio=q == "lny", also_measured="", **lab), role="described only")
                        pr.append(r)
                        out.append(r)
                A, B = (K.get(ka), K.get(kb))
                if A is None or B is None or any((r["status"] != "complete" for r in pr)):
                    logs.append(dict(lab, status="incomplete"))
                    rows.append(dict(lab, status="incomplete"))
                    if first:
                        main += [
                            dict(lab, also_measured=also_measured(s, L, b, "lB"), time=w, status="incomplete")
                            for w in ("early", "window start")
                        ]
                    continue
                r = dict(
                    lab, status="complete", extinction_time_over_target_a=A.p["TR"] / A.tau, extinction_time_over_target_b=B.p["TR"] / B.tau
                )
                for nm, k, sg in (
                    ("dln_y", "lny", 1),
                    ("dln_ln1B", "llB", 1),
                    ("minus_dln_lambda", "llam", -1),
                    ("minus_dln_tau", "ltau", -1),
                    ("rest", "log_rest", 1),
                ):
                    r[nm] = sg * (A.p[k] - B.p[k])
                    r[nm + "_se"] = spread(A.boot[k] - B.boot[k])
                e = A.boot["pred_y"] - B.boot["pred_y"] - (A.boot["y"] - B.boot["y"])
                r.update(
                    predicted_dy=A.p["pred_y"] - B.p["pred_y"],
                    observed_dy=A.p["y"] - B.p["y"],
                    predicted_minus_observed=A.p["pred_y"] - B.p["pred_y"] - A.p["y"] + B.p["y"],
                    predicted_minus_observed_se=spread(e),
                )
                logs.append(r)
                X, Y = (Course(A), Course(B))
                steps, w0, w1 = course_steps(s, A.tau)
                cls = [
                    (
                        r["classification"]
                        if first
                        else "described only" if classify(r["low"], r["high"]) != "not detected" else "not detected"
                    )
                    for r in pr
                ]
                cls = dict(lB=cls[0], y=cls[1])
                for q in ("lB", "y"):
                    P = (X.lr, Y.lr, X.b, Y.b) if q == "lB" else (X.y, Y.y, X.yb, Y.yb)
                    final = A.p[q] - B.p[q]
                    bf = A.boot[q] - B.boot[q]
                    ok = cls[q] not in ("not detected", "undefined")
                    at = lambda v, t: v[..., min(t, v.shape[-1] - 1)]
                    Dt = lambda t: at(P[0], t) - at(P[1], t)
                    Bt = lambda t: at(P[2], t) - at(P[3], t)
                    seen = [t for t in range(1, w1 + 1) if Dt(t) * final < 0 and abs(Dt(t)) > ZP * spread(Bt(t))]
                    for t in steps:
                        d, bd = (Dt(t), Bt(t))
                        se = spread(bd)
                        r = dict(
                            lab,
                            quantity=q,
                            interval=POINT,
                            extinction_time_over_target_a=A.p["TR"] / A.tau,
                            extinction_time_over_target_b=B.p["TR"] / B.tau,
                            step=t,
                            time="window start" if t == w0 else "window end" if t == w1 else "early" if t == FIXED[s] else "",
                            status="complete",
                            final=final,
                            final_classification=cls[q],
                            D=d,
                            D_se=se,
                            D_low=d - ZP * se,
                            D_high=d + ZP * se,
                            increment=Dt(t + 1) - d,
                            increment_se=spread(Bt(t + 1) - bd),
                        )
                        r.update(
                            minus_final=d - final,
                            minus_final_se=spread(bd - bf),
                            last_step_with_other_sign=max(seen, default=0) if ok else np.nan,
                            other_sign_searched_to_step=w1,
                        )
                        if q == "lB":
                            r.update(part_random=X.n[1, t] - Y.n[1, t], part_clustered=-(X.n[0, t] - Y.n[0, t]))
                        else:
                            r.update(
                                part_random=at(X.lived[1], t) - at(Y.lived[1], t), part_clustered=-(at(X.lived[0], t) - at(Y.lived[0], t))
                            )
                        if ok:
                            with quiet():
                                sh = bd / bf
                            lo, hi = interval(sh)
                            r.update(
                                share=d / final,
                                share_low=lo,
                                share_high=hi,
                                final_sign_unstable=float((bf * final <= 0).mean()),
                                reading=reading(lo, hi),
                            )
                        else:
                            r.update(reading="not interpreted")
                        rows.append(r)
                        if first and q == "lB" and (t in (FIXED[s], w0)):
                            h = zt * r["minus_final_se"]
                            main.append(
                                dict(
                                    lab,
                                    also_measured=also_measured(s, L, b, "lB"),
                                    interval=many(48),
                                    share_interval=POINT,
                                    time=r["time"],
                                    step=t,
                                    status="complete",
                                    D=d,
                                    final=final,
                                    minus_final=d - final,
                                    se=r["minus_final_se"],
                                    z=zt,
                                    low=d - final - h,
                                    high=d - final + h,
                                    classification=classify(
                                        d - final - h,
                                        d - final + h,
                                        (
                                            ("beyond the final value", "short of the final value")
                                            if EXPECT[b] > 0
                                            else ("short of the final value", "beyond the final value")
                                        ),
                                    ),
                                    share=r.get("share", np.nan),
                                    share_low=r.get("share_low", np.nan),
                                    share_high=r.get("share_high", np.nan),
                                    reading=r["reading"],
                                    extinction_time_over_target_a=A.p["TR"] / A.tau,
                                    extinction_time_over_target_b=B.p["TR"] / B.tau,
                                )
                            )
    return dict(
        D_contrasts=frame(out), D_log_terms=frame(logs), D_first_passage=frame(form), D_course=frame(rows), D_fixed_times=frame(main)
    )


def group_E(K):
    z = zcrit("E")
    out = []
    for s in D.MSETS:
        for L in D.SIZES:
            for r in D.E_RULES:
                k, o = (f"E-{s}-{L}-{r}", D.key_of(s, L, "OR"))
                b = matched_rate(s, "OR", L)[0]
                y3 = main_y(s, r, L, b) - main_y(s, "OR", L, b)
                x, y = (K.get(k), K.get(o))
                old = (
                    "measured in group W"
                    if (s, L, r) == ("base", 160, "XOR")
                    else (
                        "interpolated from the main experiment"
                        if np.isfinite(y3)
                        else "none: outside the adoption probabilities of the main experiment"
                    )
                )
                lab = dict(
                    setting=s,
                    L=L,
                    rule=r,
                    beta=b,
                    distance_rule=1 - b / critical(s, r),
                    distance_OR=1 - b / critical(s, "OR"),
                    also_measured=old,
                    interpolated_main_pp=100 * y3,
                )
                for q in ("y", "TC", "TR", "dT"):
                    out.append(dict(K.compare(k, o, q, z, allow=False, family=24 if q == "y" else None, names=names(-1), **lab)))
                out.append(
                    dict(K.compare(k, o, "lB", z, allow=False, **lab), note="same window as OR although the extinction times differ")
                )
                if x is None or y is None:
                    out += [
                        dict(lab, quantity=q, status="incomplete", role="described only")
                        for q in ("ratio_C", "ratio_R", "ratio_C_over_ratio_R")
                    ]
                    continue
                f = lambda e, g: (lambda c, r_: dict(ratio_C=c, ratio_R=r_, ratio_C_over_ratio_R=c / r_))(
                    e["TC"] / g["TC"], e["TR"] / g["TR"]
                )
                p, q_ = (f(x.p, y.p), f(x.boot, y.boot))
                out += [
                    dict(
                        lab,
                        a=k,
                        b=o,
                        quantity=q,
                        unit="mean extinction time relative to OR" if q != "ratio_C_over_ratio_R" else "ratio of the two",
                        role="described only",
                        status="complete",
                        value_a=p[q],
                        se=spread(q_[q]),
                    )
                    for q in p
                ]
    return dict(E_contrasts=frame(out))


def cells_summary(K):
    rows = []
    for k, c in K.cells.items():
        x = K.get(k)
        r = dict(
            cell=k,
            origin="timing_scope" if c.group == "M" else "calibrated_equal",
            **{n: c.info.get(n) for n in ("setting", "rule", "L", "k", "beta")},
            status="complete" if x is not None else "incomplete",
        )
        if x is not None:
            r.update(runs=x.R, tau_target=x.tau, longest=int(x.T.max()), flags=x.flags())
            for n in x.p:
                r[n] = x.p[n]
                r[n + "_se"] = x.se.get(n, np.nan)
            if k in K.sens and all((c.home.verify(c) for c in K.sens[k])):
                r.update({f"sensitivity_{q}": v for (q, v) in K.sensitivity(k).items()})
        rows.append(r)
    return frame(rows)


def counts(T):
    """Classes per family, then for its parts. Classes are left blank while any comparison of the family is incomplete."""
    rows = []
    for name, split in (("D_contrasts", True), ("D_fixed_times", False), ("E_contrasts", True)):
        d = T[name]
        d = d[d.role.isin(["primary", "replication"])] if "role" in d else d
        for q, g in d.groupby("quantity", sort=False) if split else [("D(t) minus final value", d)]:
            miss = int((g.status != "complete").sum())
            new = g.also_measured.str.startswith("none")
            parts = [("family", g), ("not measured elsewhere", g[new]), ("also measured elsewhere", g[~new])] + (
                [] if split else [("time: " + t, h) for (t, h) in g.groupby("time", sort=False)]
            )
            for part, h in parts:
                if len(h):
                    rows.append(
                        dict(
                            summary=name,
                            indicator=q,
                            part=part,
                            comparisons=len(h),
                            incomplete=int((h.status != "complete").sum()),
                            family_size=len(g),
                            family_incomplete=miss,
                            status="incomplete" if miss else "complete",
                            **{} if miss else h.classification.value_counts().to_dict(),
                        )
                    )
    return frame(rows)


def analyse(stage, results=None):
    ctx = Ctx(stage)
    ctx.results = results or ctx.results
    K = Book(ctx)
    ctx.results.mkdir(parents=True, exist_ok=True)
    T = {}
    for f in (group_E, group_D):
        T.update(f(K))
    T["cells"] = cells_summary(K)
    T["counts"] = counts(T)
    s = []
    for k, c in K.cells.items():
        x = K.get(k)
        if x is not None and c.group != "M":
            d = series(x)
            d.insert(0, "cell", k)
            s.append(d)
    if s:
        T["series"] = pd.concat(s)
    else:
        (ctx.results / "series.csv.gz").unlink(missing_ok=True)
    for n, d in T.items():
        f = ctx.results / (n + (".csv.gz" if n == "series" else ".csv"))
        t = f.with_name("tmp." + f.name)
        d.to_csv(t, index=False, float_format="%.10g")
        t.replace(f)
    return T


if __name__ == "__main__":
    need(len(sys.argv) == 2, "usage: analyze.py smoke|main")
    T = analyse(sys.argv[1])
    print(T["counts"].to_string(index=False))
    print("cells complete", int((T["cells"].status == "complete").sum()), "of", len(T["cells"]))

"""python timing_scope/analyze.py STAGE   -> timing_scope/out/STAGE/results/*.csv (all groups; can be run at any time)
A result whose cells are not all finished is written with status "incomplete": it keeps its labels and design values but has no estimates,
so select rows by status. The series hold only the cells that have been run.
Notation: arm 0 = C (clustered), arm 1 = R (random); n = mean active sites per run, S(t) = P(T>t), all sums over runs."""

import hashlib, json, sys
import numpy as np, pandas as pd
from scipy import stats
import drive as D
from common import GRAPHS, Ctx, Missing, need

NBOOT = 2000
ALPHA = 0.05
WINDOWS = dict(main=(0.4, 0.8), early=(0.3, 0.6), late=(0.6, 1.0))
FAMILY = dict(M=18, W=48, S=27, G=12, N=8, K=6)
CHAIN = (("COIN", "OR"), ("XOR", "COIN"), ("FADE", "XOR"))
M_PAIRS = (("XOR", "OR"), ("FADE", "XOR"), ("XOR", "COIN"))
N_PAIRS = (("XOR", "OR"), ("FADE", "XOR"))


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


TAIL = ("early_term", "shift_term", "leftover", "early_term_amp", "shift_term_amp", "leftover_amp", "t_life10", "t_life50", "t_life90")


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
        self.cut = min(A.shape[-1], int(4 * self.tau) + 1) if self.near else A.shape[-1]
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
            self.bl = lr if c.group in "MSK" else None
            self.bd = np.cumsum(bS[:, 1] - bS[:, 0], -1) if self.bl is not None else None
            self.boot = estimate(bn, bS, W @ self.Tsum / self.R, self.tau, self.end)
        self.p = {k: float(v) for (k, v) in estimate(n, self.S, self.Tsum.sum(0) / self.R, self.tau, self.end).items()}
        self.se = {k: spread(v) for (k, v) in self.boot.items()}
        if self.near:
            self.se.update({k: np.nan for k in self.se if k in TAIL})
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

    def by_graph(self, G):
        """Estimates per graph realization (batch % G)."""
        g = np.arange(len(self.A)) % G
        A = np.stack([self.A[g == j].sum(0) for j in range(G)])
        R = self.R / G
        T = np.stack([self.Tsum[g == j].sum(0) for j in range(G)]) / R
        return estimate(A[:, :, 0, : self.cut] / R, A[:, :, 1, : self.cut] / R, T, self.tau, self.end)

    def pooled_errors(self, G):
        """Standard errors of the pooled estimates for these G graphs: batches are resampled within every graph. With g batches per graph the
        resampled variance is (g-1)/g of the unbiased one, which is corrected. The spread between graphs is not included."""
        nb = len(self.A)
        g = nb // G
        need(g * G == nb and g > 1, "batches per graph")
        rng = np.random.Generator(np.random.PCG64(int(hashlib.sha256((self.key + " strata").encode()).hexdigest()[:12], 16)))
        W = np.zeros((NBOOT, nb))
        for j in range(G):
            W[:, j::G] = rng.multinomial(g, np.full(g, 1 / g), NBOOT)
        mix = lambda f: np.stack([W @ self.A[:, x, f, : self.cut] for x in (0, 1)], 1) / self.R
        e = estimate(mix(0), mix(1), W @ self.Tsum / self.R, self.tau, self.end)
        return {q: spread(e[q]) * (g / (g - 1)) ** 0.5 for q in ("y", "lB")}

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
            f.append("near critical (only ln(1/B) is compared, no standard errors for the shift terms)")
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
        return dict(difference_pp=100 * d, low_pp=100 * low, high_pp=100 * high)
    if name == "lny":
        return dict(ratio_a_over_b=np.exp(d), ratio_low=np.exp(low), ratio_high=np.exp(high))
    return {}


RAW = ("TC", "TR", "dT", "y")


class Book:
    """Lazy access to the cells of a stage."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.cells = {}
        self.sens = {}
        self.fits = {}
        self.memo = {}
        self.slopes = {}
        for group in (
            D.m_cells(ctx),
            D.w_cells(ctx),
            D.matched_cells(ctx, D.k_fits(ctx)),
            D.s_fixed(ctx),
            D.s_matched(ctx),
            D.g_cells(ctx),
            D.n_cells(ctx),
        ):
            for c in group:
                need(c.key not in self.cells, "duplicate key", c.key)
                if "sens" in c.info:
                    self.sens.setdefault(c.info["sens"], []).append(c)
                    continue
                if c.group == "S":
                    c.info["tau"] = D.or_life(ctx, c.info["L"], c.info["k"])[0]
                self.cells[c.key] = c
        for f in D.k_fits(ctx) + D.s_fits(ctx) + D.n_fits(ctx):
            self.fits[f["key"]] = f

    def get(self, key):
        """Cell estimates, or None if the cell (or its target) is missing."""
        if key not in self.memo:
            c = self.cells[key]
            try:
                self.memo[key] = Cell(self.ctx, c) if c.info["tau"] else None
            except Missing:
                self.memo[key] = None
        return self.memo[key]

    def sensitivity(self, key):
        """Absolute slopes d(y, ln y, ln(1/B), ln ln(1/B))/d ln(extinction time) next to the target, from the neighboring rates of the same rule."""
        if key not in self.slopes:
            if key in self.fits:
                f = self.fits[key]
                b, cells, _ = D.match(self.ctx, f, self.ctx.load)
                need(b == self.ctx.beta(key), "fit file differs from its cells", key)
                pts = [Cell(self.ctx, c, False).p for c in cells]
            else:
                pts = [Cell(self.ctx, c, False).p for c in self.sens[key]] + [self.get(key).p]
            x = [p["ltau"] for p in pts]
            self.slopes[key] = {k: slope(x, [p[k] for p in pts], np.log(self.cells[key].info["tau"])) for k in ("y", "lny", "lB", "llB")}
        return self.slopes[key]

    def allowance(self, x, name, z):
        """Extinction-time-matching error of an estimate: sensitivity x (|remaining mismatch| + z x its standard error). Zero for the OR run that defines
        the target."""
        i = x.c.info
        src = x.key if x.key in self.sens else i.get("fit")
        if src is None or (x.c.group == "G" and i["rule"] == "OR"):
            return 0.0
        rel = x.p["TR"] / x.tau
        se = x.se["TR"] / x.p["TR"]
        if x.c.group != "M" and x.c.group != "K":
            m, s = D.or_life(self.ctx, i["L"], i["k"])
            se = np.hypot(se, s / m)
        v = self.sensitivity(src)[name]
        return float(v * (abs(np.log(rel)) + z * se))

    def graph_allowance(self, x, name, tq, z, G):
        """Extinction-time-matching error of a mean over G graphs, with the graph as the unit throughout: sensitivity of the graph mean to the mean
        extinction time on the five grid rates, times (remaining mismatch + t quantile x standard error over graphs + z x standard error of the target).
        """
        key = x.c.info["fit"]
        i = x.c.info
        if (key, G) not in self.slopes:
            f = self.fits[key]
            b, cells, _ = D.match(self.ctx, f, self.ctx.load)
            need(b == self.ctx.beta(key), "fit file differs from its cells", key)
            P = [Cell(self.ctx, c, False).by_graph(G) for c in cells]
            u = [np.log(np.mean(p["TR"])) for p in P]
            self.slopes[key, G] = {k: slope(u, [np.mean(p[k]) for p in P], np.log(x.tau)) for k in ("y", "lB")}
        T = x.by_graph(G)["TR"]
        m, s = D.or_life(self.ctx, i["L"], i["k"])
        return float(self.slopes[key, G][name] * (abs(np.log(T.mean() / x.tau)) + tq * T.std(ddof=1) / G**0.5 / T.mean() + z * s / m))

    def compare(self, a, b, name, z, ratio=False, allow=True, names=None, family=None, use=True, **label):
        """x_a - x_b with interval z x SE + allowances, in the unit of the quantity (column unit). For y the columns ..._pp repeat the
        difference in percentage points; for ln y (ratio=True) the columns ratio... give y_a/y_b. use=False: raw values only, no class."""
        row = dict(
            label,
            a=a,
            b=b,
            quantity=name,
            unit=UNIT.get(name, ""),
            role="primary" if family else "raw scale" if use else "raw values, not to be interpreted",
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
    """Course of the difference between two rules, as a share of its final value. rows: the primary comparisons of the pair from the comparison
    table (ln(1/B), and ln y or y); their classification, matching allowance included, is taken over unchanged.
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
        row = dict(label, a=a, b=b, quantity=q, course="amplitude: ln(1/B)" if q == "lB" else "effect: y")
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


def common_settle(X):
    """The settling criterion applied to the mean over the rules of ln(n_R/n_C), relative to the mean of their window values. The longer check
    ends at the earliest end of the checks of the single rules (checked_to_step)."""
    end = min((x.end for x in X))
    with quiet():
        lr = np.mean([np.log(pos(x.n[1][: end + 1])) - np.log(pos(x.n[0][: end + 1])) for x in X], 0)
        bl = np.mean([x.bl[:, : end + 1] for x in X], 0)
    v = settle(bl, np.mean([x.boot["lB"] for x in X], 0), end)
    ok = np.isfinite(v)
    w = window(X[0].tau, "main")[-1]
    cp = np.mean([x.p["lB"] for x in X])
    cb = np.mean([x.boot["lB"] for x in X], 0)
    return dict(
        t_amp_common_steps=float(settle(lr, cp, end)),
        t_amp_common_se_steps=spread(v),
        checked_to_step=end,
        t_amp_common_window_steps=float(settle(lr, cp, w)),
        t_amp_common_window_se_steps=spread(settle(bl, cb, w)),
        window_end_step=int(w),
    )


def group_M(K):
    z = zcrit("M")
    out, logs, pred, common, diff, form = ([], [], [], [], [], [])
    for s in D.MSETS:
        for L in (160, 320):
            key = lambda r: D.m_key(s, L, r)
            lab = dict(setting=s, L=L)
            for a, b in M_PAIRS:
                q = dict(lab, pair=f"{a}-{b}")
                main = [K.compare(key(a), key(b), "lny", z, ratio=True, family=18, **q), K.compare(key(a), key(b), "lB", z, family=18, **q)]
                out += main + [K.compare(key(a), key(b), v, z, allow=v == "y", **q) for v in RAW]
                form += formation(K, main[::-1], **q)
                A, B = (K.get(key(a)), K.get(key(b)))
                if A is None or B is None:
                    logs.append(dict(q, status="incomplete"))
                    pred.append(dict(q, status="incomplete"))
                    continue
                r = dict(q, status="complete")
                for nm, k, sg in (
                    ("dln_y", "lny", 1),
                    ("dln_ln1B", "llB", 1),
                    ("minus_dln_lambda", "llam", -1),
                    ("minus_dln_tau", "ltau", -1),
                    ("rest", "log_rest", 1),
                ):
                    r[nm] = sg * (A.p[k] - B.p[k])
                    r[nm + "_se"] = spread(A.boot[k] - B.boot[k])
                logs.append(r)
                g = lambda E: (E["pred_y"], E["y"])
                pa, ya = g(A.p)
                pb, yb = g(B.p)
                da = A.boot["pred_y"] - B.boot["pred_y"]
                dy = A.boot["y"] - B.boot["y"]
                se = spread(da - dy)
                e = pa - pb - (ya - yb)
                pred.append(
                    dict(
                        q,
                        status="complete",
                        predicted_difference=pa - pb,
                        predicted_se=spread(da),
                        observed_difference=ya - yb,
                        observed_se=spread(dy),
                        predicted_minus_observed=e,
                        se=se,
                        low=e - z * se,
                        high=e + z * se,
                        z=z,
                    )
                )
                m = max(A.n.shape[-1], B.n.shape[-1])
                sa, sb = (series(A, m), series(B, m))
                o = pd.DataFrame(dict(q, t=sa.t))
                for c in ("ln_nR_over_nC", "growth", "recovery", "dT_so_far"):
                    o[c] = sa[c] - sb[c]
                for c in ("ln_nR_over_nC", "growth", "dT_so_far"):
                    o[c + "_se"] = np.hypot(sa[c + "_se"], sb[c + "_se"])
                diff.append(o)
            X = [K.get(key(r)) for r in D.M_RULES]
            if any((x is None for x in X)):
                common.append(dict(lab, status="incomplete"))
                continue
            f = lambda E: sum((e["pred_y"] for e in E)) / sum((e["y"] for e in E))
            common.append(
                dict(
                    lab,
                    status="complete",
                    rules=len(X),
                    mean_predicted_y=np.mean([x.p["pred_y"] for x in X]),
                    mean_observed_y=np.mean([x.p["y"] for x in X]),
                    predicted_over_observed=f([x.p for x in X]),
                    se=spread(f([x.boot for x in X])),
                    **common_settle(X),
                )
            )
    return (
        dict(
            M_contrasts=frame(out),
            M_log_terms=frame(logs),
            M_prediction_common=frame(common),
            M_prediction_contrast=frame(pred),
            M_difference_course=frame(form),
        ),
        pd.concat(diff) if diff else None,
    )


W_Q = ("TC", "TR", "dT", "y", "lB")


def near(K, *keys):
    """Cells that end with OR at XOR's rate (0.2% below the critical rate): only ln(1/B) in the window [0.4, 0.8] tau* is classified;
    the other quantities keep their values and intervals with the classification "not used"."""
    return any((k == "W-base-OR@XOR" or k == "W-base-XOR2OR-s10@XOR" for k in keys))


def group_W(K):
    z = zcrit("W")
    out, phi, last = ([], [], [])
    for c in [c for c in K.cells.values() if c.group == "W" and c.info["kind"] != "fixed"]:
        i = c.info
        s = i["setting"]
        lab = dict(kind=i["kind"], setting=s, first=i["a"], then=i["b"], step=i["step"], rate=i.get("rate", "matched"))
        aa, bb = (D.w_control(s, r, i.get("rate")) for r in (i["a"], i["b"]))
        for q in W_Q:
            for ref, k in (("first rule throughout", aa), ("second rule throughout", bb)):
                out.append(
                    K.compare(
                        c.key,
                        k,
                        q,
                        z,
                        allow=False,
                        use=q == "lB" or not near(K, c.key, k),
                        names=("higher", "lower"),
                        family=48 if i["kind"] == "primary" and q in ("y", "lB") else None,
                        reference=ref,
                        window_contains_switch=i["step"] > window(i["tau"], "main")[0],
                        **lab,
                    )
                )
        X, A, B = (K.get(c.key), K.get(aa), K.get(bb))
        for q in ("y", "lB"):
            if q == "y" and near(K, c.key, aa, bb):
                continue
            if None in (X, A, B):
                phi.append(dict(lab, quantity=q, status="incomplete"))
                continue
            gap = A.p[q] - B.p[q]
            se = spread(A.boot[q] - B.boot[q])
            ok = abs(gap) > 5 * se
            with quiet():
                f = (X.boot[q] - B.boot[q]) / (A.boot[q] - B.boot[q])
            phi.append(
                dict(
                    lab,
                    quantity=q,
                    status="complete",
                    gap_first_minus_second=gap,
                    gap_se=se,
                    position=(X.p[q] - B.p[q]) / gap if ok else np.nan,
                    position_se=spread(f) if ok else np.nan,
                    note="" if ok else "gap below five standard errors: use the differences",
                )
            )
    o = frame(out)
    for (s, a, b, q), g in o[(o.kind == "primary") & (o.reference == "first rule throughout")].groupby(
        ["setting", "first", "then", "quantity"], sort=False
    ):
        if (g.status != "complete").any():
            last.append(dict(setting=s, first=a, then=b, quantity=q, status="incomplete"))
            continue
        g = g.sort_values("step")
        nd = (g.classification == "not detected").values
        i = len(nd)
        while i and nd[i - 1]:
            i -= 1
        last.append(
            dict(
                setting=s,
                first=a,
                then=b,
                quantity=q,
                status="complete",
                no_detected_difference_from_step=float(g.step.iloc[i]) if i < len(nd) else np.nan,
                largest_half_width=((g.high - g.low) / 2).iloc[min(i, len(nd) - 1) :].max(),
            )
        )
    rate = []
    for q in W_Q:
        k = lambda r, o: D.w_control("base", r, o)
        for what, a, b in (
            ("rule at the OR rate: XOR-OR", k("XOR", "OR"), k("OR", "OR")),
            ("rule at the XOR rate: XOR-OR", k("XOR", "XOR"), k("OR", "XOR")),
            ("rate under OR: XOR rate-OR rate", k("OR", "XOR"), k("OR", "OR")),
            ("rate under XOR: XOR rate-OR rate", k("XOR", "XOR"), k("XOR", "OR")),
            ("matched rule and rate together: XOR-OR", k("XOR", "XOR"), k("OR", "OR")),
        ):
            rate.append(K.compare(a, b, q, z, allow=False, use=q == "lB", names=("higher", "lower"), contrast=what))
    return dict(W_differences=o, W_position=frame(phi), W_settled_step=frame(last), W_rule_and_rate=frame(rate))


def group_K(K):
    z = zcrit("K")
    out = []
    for s in D.MSETS:
        for L in (160, 320):
            for q in ("lny", "lB"):
                out.append(
                    K.compare(
                        f"K-{s}-{L}-COINP",
                        D.m_key(s, L, "COIN"),
                        q,
                        z,
                        ratio=q == "lny",
                        family=6,
                        names=("COIN-permanent larger", "COIN-permanent smaller"),
                        setting=s,
                        L=L,
                        pair="COINP-COIN",
                    )
                )
            for q in RAW:
                out.append(
                    K.compare(
                        f"K-{s}-{L}-COINP",
                        D.m_key(s, L, "COIN"),
                        q,
                        z,
                        allow=q == "y",
                        names=("COIN-permanent larger", "COIN-permanent smaller"),
                        setting=s,
                        L=L,
                        pair="COINP-COIN",
                    )
                )
    return dict(K_contrasts=frame(out))


def group_S(K):
    z = zcrit("S")
    out, fixed, size, form = ([], [], [], [])
    pt = stats.norm.ppf(1 - ALPHA / 2)
    for L in D.S_L:
        for k in D.S_K:
            lab = dict(L=L, k=k, density=k / L / L, diagonal_1pct=k == L * L // 100)
            for a, b in CHAIN:
                main = [K.compare(D.s_key(L, k, a), D.s_key(L, k, b), q, z, family=27, pair=f"{a}-{b}", **lab) for q in ("y", "lB")]
                out += main
                for q in RAW[:3]:
                    out.append(K.compare(D.s_key(L, k, a), D.s_key(L, k, b), q, z, allow=False, pair=f"{a}-{b}", **lab))
                form += formation(K, main[::-1], pair=f"{a}-{b}", **lab)
            for q in ("TC", "TR", "dT", "y", "lB", "lam", "lamdT"):
                fixed.append(
                    K.compare(
                        D.s_key(L, k, "XORfix"),
                        D.s_key(L, k, "OR"),
                        q,
                        pt,
                        allow=False,
                        names=("higher", "lower"),
                        pair="XOR-OR, each at one rate (pointwise 95%)",
                        **lab,
                    )
                )
    for r, kind in (
        ("OR", "one rate"),
        ("XORfix", "one rate"),
        ("XOR", "matched per cell"),
        ("COIN", "matched per cell"),
        ("FADE", "matched per cell"),
    ):
        steps = [("L", dict(k=k), D.s_key(L2, k, r), D.s_key(L1, k, r), L1, L2) for k in D.S_K for (L1, L2) in zip(D.S_L, D.S_L[1:])] + [
            ("k (density changes too)", dict(L=L), D.s_key(L, k2, r), D.s_key(L, k1, r), k1, k2)
            for L in D.S_L
            for (k1, k2) in zip(D.S_K, D.S_K[1:])
        ]
        for what, fix, a, b, x1, x2 in steps:
            for q in ("y", "lB", "lamdT"):
                size.append(
                    K.compare(
                        a,
                        b,
                        q,
                        pt,
                        allow=False,
                        names=("higher", "lower"),
                        rule=r,
                        rates=kind,
                        changed=what,
                        held=str(fix),
                        from_=x1,
                        to=x2,
                    )
                )
    return dict(S_contrasts=frame(out), S_one_rate=frame(fixed), S_size=frame(size), S_difference_course=frame(form))


def group_G(K):
    z = zcrit("G")
    out, mono, path = ([], [], [])
    for M in D.G_M:
        for a, b in CHAIN:
            for q in ("y", "lB"):
                out.append(K.compare(f"G-{M}-{a}", f"G-{M}-{b}", q, z, family=12, clusters=M, pair=f"{a}-{b}"))
            for q in RAW[:3]:
                out.append(K.compare(f"G-{M}-{a}", f"G-{M}-{b}", q, z, allow=False, clusters=M, pair=f"{a}-{b}"))
    zs = stats.norm.ppf(1 - ALPHA / 2 / 20)
    for r in ("OR",) + D.S_RULES:
        end = D.s_key(D.G_L, D.G_K, r)
        keys = [end] + [f"G-{M}-{r}" for M in D.G_M]
        X = [K.get(k) for k in keys]
        Ms = (1,) + D.G_M
        for q in ("y", "lB"):
            if None in X:
                mono.append(dict(rule=r, quantity=q, status="incomplete"))
            else:
                v = [x.p[q] for x in X] + [0.0]
                mono.append(
                    dict(
                        rule=r,
                        quantity=q,
                        status="complete",
                        **{f"M{m}": w for (m, w) in zip(Ms + (1024,), v)},
                        decreasing_at_all_six_points=bool((np.diff(v) < 0).all()),
                    )
                )
            for i in range(5):
                x = X[i]
                y = X[i + 1] if i < 4 else 0
                lab = dict(rule=r, quantity=q, M_from=(Ms + (1024,))[i], M_to=(Ms + (1024,))[i + 1])
                if x is None or y is None:
                    path.append(dict(lab, status="incomplete"))
                    continue
                d = x.p[q] - (y.p[q] if i < 4 else 0)
                se = spread(x.boot[q] - (y.boot[q] if i < 4 else 0))
                path.append(dict(lab, status="complete", drop=d, se=se, low=d - zs * se, high=d + zs * se, z=zs))
    return dict(G_contrasts=frame(out), G_six_points=frame(mono), G_steps=frame(path))


def group_N(K):
    a0 = ALPHA / 2 / FAMILY["N"]
    z = stats.norm.ppf(1 - a0)
    out, types, both = ([], [], [])
    for g in D.N_TYPES:
        G = 1 if g == "torus" else len(json.load(open(GRAPHS / f"{g}.json"))["graphs"]) if (GRAPHS / f"{g}.json").exists() else 20
        for r in D.N_RULES:
            x = K.get(f"N-{g}-{r}")
            lab = dict(graph=g, rule=r, realizations=G)
            if x is None:
                types.append(dict(lab, status="incomplete"))
                continue
            row = dict(
                lab,
                status="complete",
                inner_share_C=x.inner[0],
                inner_share_R=x.inner[1],
                TR_pooled_steps=x.p["TR"],
                y_pooled=x.p["y"],
                lB_pooled=x.p["lB"],
            )
            if G > 1:
                e = x.by_graph(G)
                se = x.pooled_errors(G)
                for q in ("y", "lB"):
                    row.update(
                        {
                            q + "_pooled_se": se[q],
                            q + "_graph_mean": np.mean(e[q]),
                            q + "_graph_mean_se": np.std(e[q], ddof=1) / G**0.5,
                            q + "_graph_sd": np.std(e[q], ddof=1),
                        }
                    )
                row.update(pooled_se_from="batches within graphs (these graphs)", graph_mean_se_from=f"{G} graphs")
            else:
                row.update(y_pooled_se=x.se["y"], lB_pooled_se=x.se["lB"], pooled_se_from="batches")
            types.append(row)
        for a, b in N_PAIRS:
            for q in ("y", "lB") + RAW[:3]:
                ka, kb = (f"N-{g}-{a}", f"N-{g}-{b}")
                lab = dict(graph=g, pair=f"{a}-{b}")
                prim = q in ("y", "lB")
                fam = 8 if prim else None
                if G == 1:
                    out.append(dict(K.compare(ka, kb, q, z, family=fam, allow=prim, **lab), se_from="run batches"))
                    continue
                A, B = (K.get(ka), K.get(kb))
                row = dict(
                    lab, a=ka, b=kb, quantity=q, unit=UNIT[q], role="primary" if prim else "raw scale", family=fam, se_from=f"{G} graphs"
                )
                if A is None or B is None:
                    out.append(dict(row, status="incomplete"))
                    continue
                tq = stats.t.ppf(1 - a0, G - 1)
                d = A.by_graph(G)[q] - B.by_graph(G)[q]
                se = d.std(ddof=1) / G**0.5
                try:
                    al = K.graph_allowance(A, q, tq, z, G) + K.graph_allowance(B, q, tq, z, G) if prim else 0.0
                except Missing:
                    out.append(dict(row, status="incomplete"))
                    continue
                m, h = (d.mean(), tq * se + al)
                out.append(
                    dict(
                        row,
                        status="complete",
                        value_a=A.by_graph(G)[q].mean(),
                        value_b=B.by_graph(G)[q].mean(),
                        difference=m,
                        se=se,
                        allowance=al,
                        z=tq,
                        low=m - h,
                        high=m + h,
                        classification=classify(m - h, m + h),
                        **scales(q, m, m - h, m + h),
                    )
                )
    for r in D.N_RULES:
        S = K.get(D.s_key(D.G_L, D.G_K, r))
        Gs = [("G", f"M={M}", x) for (M, x) in zip((1,) + D.G_M, [S] + [K.get(f"G-{M}-{r}") for M in D.G_M])]
        Ns = [("N", g, K.get(f"N-{g}-{r}")) for g in D.N_TYPES]
        if any((x is None for (_, _, x) in Gs + Ns)):
            both.append(dict(rule=r, status="incomplete"))
            continue
        P = [(s, l, x.inner[0], x.p["y"], x.p["lB"], x.se["y"], x.se["lB"], "pooled runs") for (s, l, x) in Gs] + [
            ("G", "M=1024 (random start)", S.inner[1], 0.0, 0.0, 0.0, 0.0, "by definition")
        ]
        for s, l, x in Ns:
            if l == "torus":
                P.append((s, l, x.inner[0], x.p["y"], x.p["lB"], x.se["y"], x.se["lB"], "pooled runs"))
                continue
            G = len(json.load(open(GRAPHS / f"{l}.json"))["graphs"])
            e = x.by_graph(G)
            f = lambda v: np.std(v, ddof=1) / G**0.5
            P.append((s, l, x.inner[0], np.mean(e["y"]), np.mean(e["lB"]), f(e["y"]), f(e["lB"]), f"mean over {G} graphs"))
        lo, hi = (f([f2([p[2] for p in P if p[0] == s]) for s in "GN"]) for (f, f2) in ((max, min), (min, max)))
        both += [
            dict(
                rule=r,
                status="complete",
                group=s,
                point=l,
                inner_share=i,
                y=y,
                lB=b,
                y_se=e,
                lB_se=eb,
                estimate_from=src,
                in_common_range=bool(lo - 1e-12 <= i <= hi + 1e-12),
            )
            for (s, l, i, y, b, e, eb, src) in P
        ]
    return dict(N_contrasts=frame(out), N_types=frame(types), N_beside_G=frame(both))


def named(n):
    """Column name with its unit: _steps, _per_step; y, B, ratios and logarithms have none."""
    base = n.split("_", 1)[1] if n.startswith(("early_", "late_")) and n not in ("early_term", "early_term_amp") else n
    return n + (
        "_steps"
        if base in ("TC", "TR", "dT", "shift") or base.startswith(("early_term", "shift_term", "leftover", "t_"))
        else "_per_step" if base in ("lam", "lamC", "lam_gap") else ""
    )


def cells_summary(K):
    rows = []
    for k, c in K.cells.items():
        x = K.get(k)
        r = dict(
            cell=k,
            group=c.group,
            **{n: c.info.get(n) for n in ("setting", "rule", "L", "k", "M", "graph", "a", "b", "step", "rate", "kind", "beta")},
            status="complete" if x is not None else "incomplete",
        )
        if x is not None:
            r.update(
                runs=x.R,
                tau_target=x.tau,
                longest=int(x.T.max()),
                flags=x.flags(),
                near_critical=x.near,
                settle_checked_to_step=x.end,
                ratio_defined_to_step=x.last_ratio,
                inner_share_C=x.inner[0],
                inner_share_R=x.inner[1],
                components_C=x.parts[0],
                components_R=x.parts[1],
                first_step_arrivals_C=x.arr[0, 0],
                first_step_arrivals_R=x.arr[1, 0],
                repeat_share_C=1 - x.u[0].sum() / x.succ[0].sum() if x.succ[0].sum() else np.nan,
                repeat_share_R=1 - x.u[1].sum() / x.succ[1].sum() if x.succ[1].sum() else np.nan,
            )
            for n in x.p:
                u = named(n)
                r[u] = x.p[n]
                r[u + "_se"] = x.se.get(n, np.nan)
        rows.append(r)
    return frame(rows)


def counts(T):
    """How many primary comparisons of each table and quantity fall in each class. Left blank while any comparison of the family is incomplete."""
    rows = []
    for name in ("M_contrasts", "W_differences", "S_contrasts", "G_contrasts", "N_contrasts", "K_contrasts"):
        d = T[name]
        d = d[d.role == "primary"]
        for q, g in d.groupby("quantity", sort=False):
            miss = int((g.status != "complete").sum())
            r = dict(summary=name, quantity=q, comparisons=len(g), incomplete=miss, status="incomplete" if miss else "complete")
            if not miss:
                r.update(g.classification.value_counts().to_dict())
            rows.append(r)
    return frame(rows)


def analyse(stage, results=None):
    ctx = Ctx(stage)
    ctx.results = results or ctx.results
    K = Book(ctx)
    ctx.results.mkdir(parents=True, exist_ok=True)
    T, diff = group_M(K)
    for f in (group_W, group_K, group_S, group_G, group_N):
        T.update(f(K))
    T["cells"] = cells_summary(K)
    T["counts"] = counts(T)
    s = []
    for k in K.cells:
        x = K.get(k)
        if x is not None:
            d = series(x)
            d.insert(0, "cell", k)
            s.append(d)
    if s:
        T["series"] = pd.concat(s)
    if diff is not None:
        T["series_rule_differences"] = diff
    for n, d in T.items():
        big = n.startswith("series")
        f = ctx.results / (n + (".csv.gz" if big else ".csv"))
        t = f.with_name("tmp." + f.name)
        d.to_csv(t, index=False, float_format="%.10g")
        t.replace(f)
    for old in ("series", "series_rule_differences"):
        if old not in T:
            (ctx.results / (old + ".csv.gz")).unlink(missing_ok=True)
    return T


if __name__ == "__main__":
    need(len(sys.argv) == 2, "usage: analyze.py smoke|main")
    T = analyse(sys.argv[1])
    print(T["counts"].to_string(index=False))
    print("cells complete", int((T["cells"].status == "complete").sum()), "of", len(T["cells"]))

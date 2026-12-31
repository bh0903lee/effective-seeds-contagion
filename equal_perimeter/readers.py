"""Readers of the binary outputs of shapes.cpp and of ancestor_clusters/contact_process.cpp, and the hashes listed for them.

site_hash in an output: the hash of the sites of a start as the program read them (design.site_hash gives the same value)."""
import hashlib
from pathlib import Path

import numpy as np


def need(ok, *why):
    if not ok:
        raise ValueError(" ".join(map(str, why)))


def read_direct(file):
    """alive, n: active runs and sums of active sites [batches, times]; T: extinction time of every run; geometry of the start."""
    b = Path(file).read_bytes()
    head = np.frombuffer(b, "<i8", 20)
    need(head[0] == 41111, "not an output of mode direct:", file)
    batches, runs, length, cap, L = map(int, head[1:6])
    g = [int(v) for v in head[6:20]]
    lam, dt = np.frombuffer(b, "<f8", 2, 160)
    seed, sites = (int(v) for v in np.frombuffer(b, "<u8", 2, 176))
    x = np.frombuffer(b, "<i8", batches * 2 * length, 192).reshape(batches, 2, length)
    T = np.frombuffer(b, "<f8", offset=192 + x.nbytes)
    need(len(T) == runs, "size of", file)
    return dict(batches=batches, runs=runs, cap=cap, L=L, lam=float(lam), dt=float(dt), seed=seed, site_hash=sites, alive=x[:, 0], n=x[:, 1], T=T,
                geometry=dict(k=g[0], P=g[1], Q=g[2], components=g[3], active=g[4:9], inactive=g[9:14]))


def read_dual(file):
    """Per batch and recorded time: alive (active runs), sizes (sums of |K| over them), used (runs used for the overlaps),
    sums [.., starts] of X_A and products [.., starts, starts] of X_A X_B over the runs used."""
    b = Path(file).read_bytes()
    head = np.frombuffer(b, "<i8", 8)
    need(head[0] == 41112, "not an output of mode dual:", file)
    batches, runs, nt, select, L, S, extent = map(int, head[1:])
    lam, dt = np.frombuffer(b, "<f8", 2, 64)
    seed = int(np.frombuffer(b, "<u8", 1, 80)[0])
    x = np.frombuffer(b, "<i8", offset=88)
    N = nt + 1
    need(len(x) == 2 * S + batches * N * (3 + S + S * S), "size of", file)
    k, sites, x = x[:S], [int(v) for v in x[S:2 * S].view("<u8")], x[2 * S:]
    part = lambda i, *shape: x[i:i + batches * N * int(np.prod(shape, dtype=int))].reshape(batches, N, *shape)
    c = batches * N
    return dict(batches=batches, runs=runs, nt=nt, select=select, L=L, extent=extent, lam=float(lam), dt=float(dt), seed=seed, k=k, site_hash=sites,
                alive=part(0), sizes=part(c), used=part(2 * c), sums=part(3 * c, S), products=part(3 * c + c * S, S, S))


def read_contact(file):
    """Output of contact_process.cpp: alive, n [batches, times]; T of every run if it was stored."""
    b = Path(file).read_bytes()
    head = np.frombuffer(b, "<i8", 8)
    need(head[0] == 40711, "not an output of contact_process:", file)
    batches, runs, length, _, _, nt, bins = map(int, head[1:])
    o = 64 + 8 * nt + 8 * batches * nt * bins
    x = np.frombuffer(b, "<i8", batches * 2 * length, o).reshape(batches, 2, length)
    last = np.frombuffer(b, "<f8", offset=o + x.nbytes)
    keep = runs <= 1 << 20
    need(len(last) == (runs if keep else 2 * batches), "size of", file)
    return dict(runs=runs, batches=batches, alive=x[:, 0], n=x[:, 1], T=last if keep else None)


def contact_hash(file):
    """SHA-256 of a contact_process output without the float64 block at its end (the rule of data/ancestor_clusters/cells.csv)."""
    b = Path(file).read_bytes()
    batches, runs = (int(v) for v in np.frombuffer(b, "<i8", 3)[1:])
    return hashlib.sha256(b[: len(b) - 8 * (runs if runs <= 1 << 20 else 2 * batches)]).hexdigest()


def output_hash(file):
    """SHA-256 listed in data/equal_perimeter/cells.csv: of the whole output of mode dual, and of an output of mode direct without the
    float64 extinction times at its end, whose last digits may depend on the compiler."""
    b = Path(file).read_bytes()
    if np.frombuffer(b, "<i8", 1)[0] == 41111:
        b = b[: len(b) - 8 * int(np.frombuffer(b, "<i8", 3)[2])]
    return hashlib.sha256(b).hexdigest()

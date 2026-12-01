"""Instance generators: synthetic families, DataCo storage assignment, Freeland-Wang style
Euclidean grid, and 8-item block subproblems of QAPLIB instances."""
import itertools
import os
import zlib
import numpy as np
import pandas as pd

from .space import qap_cost

FAMILIES = ("dataco", "random_tai", "grid_sparse")
QAPLIB_NAMES = ["nug12", "chr12a", "had12", "rou12", "scr12", "tai12a", "els19", "nug20"]


def grid_D(n):
    """Two-row pick face (column-major slots): Manhattan slot distances and distance to the depot."""
    P = np.array([(r, c) for c in range(5) for r in range(2)][:n], float)
    return np.abs(P[:, None] - P[None]).sum(-1), np.abs(P[:, 1] + 1) + P[:, 0]


def load_dataco_cooccurrence(csv_path, n_categories=20):
    """Order-by-category incidence matrix (orders x top-20 product categories) from the
    public DataCo Smart Supply Chain dataset (DataCoSupplyChainDataset.csv)."""
    O = pd.read_csv(csv_path, encoding="latin-1", usecols=["Order Id", "Category Name"])
    cats = O["Category Name"].value_counts().index[:n_categories]
    return pd.crosstab(O["Order Id"], O["Category Name"])[cats].values > 0


def synthetic(kind, n, seed, dataco_X=None):
    """Return (F, D, L) for one synthetic instance. kind in {'dataco', 'random_tai', 'grid_sparse', 'euclid_grid'}."""
    r = np.random.default_rng(seed)
    D, d0 = grid_D(n)
    if kind == "dataco":
        if dataco_X is None:
            raise ValueError("dataco instances need the order-category matrix (load_dataco_cooccurrence)")
        idx = r.choice(dataco_X.shape[1], n, replace=False)
        X = dataco_X[:, idx].astype(float)
        F = X.T @ X
        f = np.diag(F).copy()
        np.fill_diagonal(F, 0)
        lin = np.outer(f, d0)                      # pick frequency x distance to depot
        ps = [r.permutation(n) for _ in range(50)]
        lam = 0.5 * np.mean([(F * D[np.ix_(p, p)]).sum() for p in ps]) / np.mean([lin[np.arange(n), p].sum() for p in ps])
        return F, D, lam * lin                     # linear part = half the quadratic part on average
    if kind == "random_tai":
        F = np.triu(r.integers(0, 100, (n, n)), 1)
        D = np.triu(r.integers(0, 100, (n, n)), 1)
        return (F + F.T).astype(float), (D + D.T).astype(float), np.zeros((n, n))
    if kind == "euclid_grid":                      # Freeland-Wang style (10 x 10 grid assumed)
        pts = np.array(divmod(r.choice(100, n, replace=False), 10)).T.astype(float)
        D = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
        F = np.triu(r.random((n, n)) * 20, 1)
        return F + F.T, D, np.zeros((n, n))
    if kind == "grid_sparse":
        F = np.triu(r.integers(0, 10, (n, n)) * (r.random((n, n)) < 0.4), 1)
        return (F + F.T).astype(float), D, np.zeros((n, n))
    raise ValueError(kind)


def freeland_wang_instance(n, seed):
    """Instances used for the Freeland-Wang reproduction check (grid size 10 x 10 assumed)."""
    r = np.random.default_rng(10_000 + 100 * n + seed)
    pts = np.array(divmod(r.choice(100, n, replace=False), 10)).T.astype(float)
    D = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
    F = np.triu(r.random((n, n)) * 20, 1)
    return F + F.T, D


def load_qaplib(path):
    t = np.array(open(path).read().split(), float)
    n = int(t[0])
    return t[1:1 + n * n].reshape(n, n), t[1 + n * n:1 + 2 * n * n].reshape(n, n)


def swap_local_search(F, D, perm):
    """Best-improvement 2-swap descent on a full QAP instance (builds the incumbent)."""
    p = np.array(perm).copy()
    c = qap_cost(F, D, p)
    while True:
        best = (0, None)
        for a, b in itertools.combinations(range(len(p)), 2):
            q = p.copy()
            q[[a, b]] = q[[b, a]]
            d = qap_cost(F, D, q) - c
            if d < best[0] - 1e-9:
                best = (d, (a, b))
        if best[1] is None:
            return p, c
        a, b = best[1]
        p[[a, b]] = p[[b, a]]
        c += best[0]


def qaplib_blocks(qaplib_dir, names=QAPLIB_NAMES, k=8, n_blocks=3):
    """Yield (name, block, S, F_S, D_T, L) for the 8-item subproblems: items outside the block S
    stay at a locally optimal incumbent; their interaction with the block becomes a linear term."""
    for name in names:
        Fq, Dq = load_qaplib(os.path.join(qaplib_dir, name + ".dat"))
        n = len(Fq)
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        inc, _ = swap_local_search(Fq, Dq, rng.permutation(n))
        for blk in range(n_blocks):
            S = np.sort(rng.choice(n, k, replace=False))
            R = np.setdiff1d(np.arange(n), S)
            T = inc[S]
            L = np.array([[(Fq[i, R] * Dq[s, inc[R]]).sum() + (Fq[R, i] * Dq[inc[R], s]).sum() for s in T] for i in S])
            yield name, blk, S, Fq[np.ix_(S, S)], Dq[np.ix_(T, T)], L

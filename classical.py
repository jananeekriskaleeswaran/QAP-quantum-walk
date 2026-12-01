"""Classical baselines and landscape measures, all counting objective evaluations until the
known optimum first appears (any tied optimum counts)."""
import itertools
import numpy as np

from .space import space


def simulated_annealing(E, A, opt, rng, R=500, budgets=(2, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000)):
    """Expected evaluations to the optimum: best budget/success ratio over a budget grid,
    R independent runs per budget, geometric cooling from 0.3*std(E) by a factor 1e-3."""
    ip, ix = A.indptr, A.indices
    deg = np.diff(ip)
    sd = E.std()
    out = {}
    for B in budgets:
        s = rng.integers(len(E), size=R)
        e = E[s]
        found = opt[s].copy()
        for t in range(B - 1):
            T = sd * 0.3 * (1e-3) ** (t / max(B - 2, 1))
            s2 = ix[ip[s] + (rng.random(R) * deg[s]).astype(int)]
            e2 = E[s2]
            acc = (e2 < e) | (rng.random(R) < np.exp(np.minimum(0, -(e2 - e) / T)))
            s = np.where(acc, s2, s)
            e = np.where(acc, e2, e)
            found |= opt[s2]
        out[B] = found.mean()
        if out[B] > 0.5:
            break
    return min((B / v for B, v in out.items() if v > 0), default=np.inf)


def restarted_local_search(E, A, opt, rng, R=300):
    """Best-improvement 2-swap descent with random restarts; each step evaluates all neighbours.
    Returns (median, mean) evaluations over R trials."""
    ip, ix = A.indptr, A.indices
    res = []
    for _ in range(R):
        ev = 0
        found = False
        while not found:
            s = int(rng.integers(len(E)))
            ev += 1
            if opt[s]:
                break
            while True:
                nb = ix[ip[s]:ip[s + 1]]
                ev += len(nb)
                if opt[nb].any():
                    found = True
                    break
                m = nb[np.argmin(E[nb])]
                if E[m] < E[s] - 1e-9:
                    s = int(m)
                else:
                    break
        res.append(ev)
    return float(np.median(res)), float(np.mean(res))


def robust_tabu_search(E, opt, n, rng, R=300, cap=500000):
    """Taillard-style robust tabu search over pairwise swaps: random tenure 0.9n-1.1n,
    aspiration on the best cost, all n(n-1)/2 neighbours counted per iteration.
    Returns (median, mean) evaluations over R runs (each capped)."""
    P, code, w, _ = space(n)
    pairs = np.array(list(itertools.combinations(range(n), 2)))
    a, b = pairs[:, 0], pairs[:, 1]
    res = []
    for _ in range(R):
        p = P[rng.integers(len(P))].copy()
        idx = int(np.searchsorted(code, p @ w))
        ev = 1
        best = E[idx]
        tl = np.zeros((n, n), int)
        it = 0
        if opt[idx]:
            res.append(ev)
            continue
        while ev < cap:
            it += 1
            Q = np.repeat(p[None], len(pairs), 0)
            Q[np.arange(len(pairs)), a] = p[b]
            Q[np.arange(len(pairs)), b] = p[a]
            ids = np.searchsorted(code, Q @ w)
            ev += len(pairs)
            if opt[ids].any():
                break
            c = E[ids]
            ok = ~((tl[a, p[b]] > it) & (tl[b, p[a]] > it)) | (c < best - 1e-9)
            if not ok.any():
                ok[:] = True
            m = np.flatnonzero(ok)[np.argmin(c[ok])]
            i_, j_ = a[m], b[m]
            ten = rng.integers(int(0.9 * n), int(np.ceil(1.1 * n)) + 1)
            tl[i_, p[i_]] = it + ten
            tl[j_, p[j_]] = it + ten
            p = Q[m].copy()
            best = min(best, c[m])
        res.append(ev)
    return float(np.median(res)), float(np.mean(res))


def ruggedness(E, A, rng, steps=20000):
    """(autocorrelation length -1/ln|r(1)| of a random swap walk, number of local optima)."""
    ip, ix = A.indptr, A.indices
    deg = np.diff(ip)
    s = int(rng.integers(len(E)))
    tr = np.empty(steps)
    for t in range(steps):
        tr[t] = E[s]
        s = int(ix[ip[s] + rng.integers(deg[s])])
    r1 = np.corrcoef(tr[:-1], tr[1:])[0, 1]
    nbmin = np.minimum.reduceat(E[ix], ip[:-1])
    return -1 / np.log(abs(r1)), int(np.sum(E <= nbmin + 1e-9))

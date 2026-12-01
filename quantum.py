"""QAOA with the all-pairs swap mixer, CVaR training with INTERP warm starts, and the
non-variational quantum-walk schedule (NV-QWOA) of Freeland and Wang (Eqs. 9-10)."""
import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import expm_multiply


def norm_exact(E):
    """Standardise the cost and clip at its 90th percentile (exact statistics)."""
    En = (E - E.mean()) / (E.std() + 1e-12)
    return np.minimum(En, np.quantile(En, 0.9))


def norm_sampled(E, rng, m=10):
    """Same normalisation from m uniformly random assignments (m evaluations, charged to QAOA)."""
    s = E[rng.integers(len(E), size=m)]
    mu, sd = s.mean(), max(s.std(), 1e-12)
    return np.minimum((E - mu) / sd, np.quantile((s - mu) / sd, 0.9))


def qaoa_probs(En, A, theta, p):
    """Output distribution of depth-p QAOA. theta = (gamma_1..gamma_p, beta_1..beta_p);
    the mixer is the swap adjacency A scaled by 1/sqrt(d), d = swaps per assignment."""
    psi = np.full(len(En), len(En) ** -0.5, complex)
    s = 1 / np.sqrt(A[0].nnz)
    for g, b in zip(theta[:p], theta[p:]):
        psi = expm_multiply(-1j * b * s * A, psi * np.exp(-1j * g * En))
    pr = np.abs(psi) ** 2
    return pr / pr.sum()


def cvar(En, pr, alpha=0.2):
    o = np.argsort(En)
    ps = pr[o]
    cum = np.cumsum(ps)
    k = np.searchsorted(cum, alpha)
    w = ps[:k + 1].copy()
    w[-1] -= cum[k] - alpha
    return float(w @ En[o][:k + 1] / alpha)


def interp(v):
    """INTERP warm start (Zhou et al. 2020): angle schedule of depth p -> p + 1."""
    p = len(v)
    return np.interp(np.linspace(0, 1, p + 1), np.linspace(0, 1, p), v)


def train_angles(train, depths=(3, 4, 5, 6)):
    """train: list of (En, A). Minimise the mean CVaR(0.2) with COBYLA; depth 3 from two starts,
    deeper depths warm-started by INTERP. Returns {depth: theta}."""
    ang = {}
    for p in depths:
        obj = lambda th: np.mean([cvar(En, qaoa_probs(En, A, th, p)) for En, A in train])
        if p == depths[0]:
            f = (np.arange(p) + 0.5) / p
            starts, it = [np.r_[0.8 * f, 0.8 * (1 - f)], np.r_[0.4 * f, 1.6 * (1 - f)]], 180
        else:
            q = ang[p - 1]
            starts, it = [np.r_[interp(q[:p - 1]), interp(q[p - 1:])]], 60 * p
        best = None
        for th0 in starts:
            r = minimize(obj, th0, method="COBYLA", options={"maxiter": it, "rhobeg": 0.1})
            if best is None or r.fun < best.fun:
                best = r
        ang[p] = best.x
    return ang


def nvqwoa_probs(E, A, params, p, clip=False):
    """NV-QWOA: phase from the standardised cost; across layers gamma rises linearly from
    beta*gamma to gamma and the walk time falls from t to beta*t (Freeland and Wang, Eq. 10).
    Their published parameters (Table I) apply with the sign of gamma flipped in this convention,
    because their Eq. 9 uses U_Q(-gamma/sigma)."""
    g, t, b = params
    Ez = (E - E.mean()) / E.std()
    if clip:
        Ez = np.minimum(Ez, np.quantile(Ez, 0.9))
    psi = np.full(len(E), len(E) ** -0.5, complex)
    for gi, ti in zip(np.linspace(b * g, g, p), np.linspace(t, b * t, p)):
        psi = expm_multiply(-1j * ti * A, psi * np.exp(-1j * gi * Ez))
    pr = np.abs(psi) ** 2
    return pr / pr.sum()


# Mean parameters reported by Freeland and Wang (Table I): n -> (depth, gamma, t, beta)
FW_TABLE_I = {5: (3, 1.5197, 0.3153, 0.4533), 6: (6, 1.8081, 0.2155, 0.3623),
              7: (10, 1.5178, 0.1649, 0.3339), 8: (17, 1.4777, 0.1367, 0.3027)}


def fw_published_params(n):
    p, g, t, b = FW_TABLE_I[n]
    return p, np.array([-g, t, b])


def train_nvqwoa(train_E, A, p, starts, maxiter=200):
    """Train the three NV-QWOA parameters once (Nelder-Mead on mean log success probability).
    train_E: list of (E, optimal_mask)."""
    obj = lambda x: -np.mean([np.log(nvqwoa_probs(E, A, x, p)[T].sum() + 1e-300) for E, T in train_E])
    return min((minimize(obj, x0, method="Nelder-Mead", options={"maxiter": maxiter}) for x0 in starts), key=lambda r: r.fun).x

"""Mixer circuit checks, Trotterised and thinned mixers, gate counts and the noise model."""
import itertools
import numpy as np
from scipy.linalg import expm


def verify_helper_qubit_partial_swap(betas=(0.13, 0.7, 2.1)):
    """Check numerically (n = 3, one-hot: 9 qubits + 1 helper) that
    H . C-SWAP_reg . exp(-i b X) . C-SWAP_reg . H, with the helper prepared in |0>,
    equals exp(-i b SWAP_reg) and returns the helper to |0>. Returns the max deviation."""
    nq = 9
    dim = 2 ** nq
    idx = np.array(list(itertools.product([0, 1], repeat=nq)))
    w = 2 ** np.arange(nq)[::-1]
    perm = [3, 4, 5, 0, 1, 2, 6, 7, 8]          # register of item 0 <-> item 1
    U = np.zeros((dim, dim))
    U[idx[:, perm] @ w, np.arange(dim)] = 1
    I = np.eye(dim)
    H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    CU = np.kron(np.diag([1, 0]), I) + np.kron(np.diag([0, 1]), U)
    worst = 0.0
    for b in betas:
        C = np.kron(H, I) @ CU @ np.kron(expm(-1j * b * np.array([[0, 1], [1, 0]])), I) @ CU @ np.kron(H, I)
        worst = max(worst, np.abs(C[:dim, :dim] - expm(-1j * b * U)).max(), np.abs(C[dim:, :dim]).max())
    return worst


def round_robin(n):
    """Circle-method schedule: n-1 rounds (n even) or n rounds (n odd) of disjoint item pairs."""
    m = n + (n % 2)
    pl = list(range(m))
    R = []
    for _ in range(m - 1):
        R.append([tuple(sorted((pl[k], pl[m - 1 - k]))) for k in range(m // 2) if max(pl[k], pl[m - 1 - k]) < n])
        pl = [pl[0]] + [pl[-1]] + pl[1:-1]
    return R


def trotter_mixer(psi, beta, nb, rounds, steps=1):
    """Apply exp(-i beta SWAP_ij) for each pair in the given rounds (one first-order Trotter pass
    per step). nb: item_swap_neighbours(n)."""
    b = beta / steps
    c, s = np.cos(b), np.sin(b)
    for _ in range(steps):
        for rnd in rounds:
            for pr in rnd:
                psi = c * psi - 1j * s * psi[nb[pr]]
    return psi


def mixer_cnots_helper(n):
    """Helper-qubit construction: 2n controlled-swap gates (8 CNOTs each) per item pair."""
    return 16 * n * (n * (n - 1) // 2)


def mixer_cnots_termwise(n, per_term):
    """Term-by-term compilation: (n(n-1)/2)^2 four-qubit partial-swap terms."""
    return per_term * (n * (n - 1) // 2) ** 2


def cost_layer_cnots(F, D):
    """2 CNOTs per nonzero ZZ coefficient between x_ia and x_jb (i < j, a != b)."""
    n = len(F)
    c = 0
    for i, j in itertools.combinations(range(n), 2):
        M = F[i, j] * D + F[j, i] * D.T
        np.fill_diagonal(M, 0)
        c += int((np.abs(M) > 1e-12).sum())
    return 2 * c


def noisy_expected_samples(p_opt, G, eps):
    """Global depolarising model, failed shots wasted: expected samples = 1 / ((1-eps)^G p_opt)."""
    return 1.0 / (((1 - eps) ** G) * p_opt)


def break_even_eps(p_opt, G, baseline_evals):
    """Per-instance error rate at which noisy expected samples equal the baseline (nan if the
    quantum method already loses without noise)."""
    x = baseline_evals * p_opt
    return 1 - (1 / x) ** (1 / G) if x > 1 else np.nan

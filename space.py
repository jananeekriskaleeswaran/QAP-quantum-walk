"""Permutation subspace, swap-graph adjacency and QAP energies.

A permutation P[m] assigns item i to slot P[m, i]. The all-pairs swap graph links two
permutations that differ by exchanging two slots; exchanging the slots of two items gives
the same operator (the sum of all transpositions).
"""
import itertools
import numpy as np
import scipy.sparse as sp

_CACHE = {}


def space(n):
    """Return (P, code, w, A): sorted permutations, their codes, code weights and the
    all-pairs swap adjacency matrix (CSR, unit weights)."""
    if n not in _CACHE:
        P = np.array(list(itertools.permutations(range(n))), np.int64)
        w = n ** np.arange(n)
        code = P @ w
        o = np.argsort(code)
        P, code = P[o], code[o]
        rows, cols = [], []
        for a, b in itertools.combinations(range(n), 2):
            Q = np.where(P == a, b, np.where(P == b, a, P))  # exchange the contents of slots a and b
            rows.append(np.arange(len(P), dtype=np.int32))
            cols.append(np.searchsorted(code, Q @ w).astype(np.int32))
        r = np.concatenate(rows)
        c = np.concatenate(cols)
        A = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(P), len(P)))
        _CACHE[n] = (P, code, w, A)
    return _CACHE[n]


def index_of(perm):
    """Index of a permutation (array of slots per item) in the sorted space."""
    n = len(perm)
    P, code, w, _ = space(n)
    return int(np.searchsorted(code, np.asarray(perm) @ w))


def item_swap_neighbours(n):
    """For each item pair (i, j), the index map perm -> perm with the slots of items i and j exchanged.
    Used for Trotterised and thinned mixers (round-robin schedule)."""
    P, code, w, _ = space(n)
    nb = {}
    for i, j in itertools.combinations(range(n), 2):
        Q = P.copy()
        Q[:, [i, j]] = Q[:, [j, i]]
        nb[(i, j)] = np.searchsorted(code, Q @ w)
    return nb


def restricted_adjacency(n, slot_pairs):
    """Swap adjacency restricted to the given slot pairs (ring / nearest-slot mixers)."""
    P, code, w, _ = space(n)
    rows, cols = [], []
    for a, b in slot_pairs:
        Q = np.where(P == a, b, np.where(P == b, a, P))
        rows.append(np.arange(len(P), dtype=np.int32))
        cols.append(np.searchsorted(code, Q @ w).astype(np.int32))
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    return sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(P), len(P)))


def energy(F, D, L=None, chunk=50000):
    """QAP cost f(pi) = sum_ij F_ij D_{pi(i) pi(j)} + sum_i L_{i pi(i)} for every permutation."""
    n = len(F)
    P = space(n)[0]
    E = np.empty(len(P))
    for s in range(0, len(P), chunk):
        Q = P[s:s + chunk]
        E[s:s + chunk] = np.einsum("ij,mij->m", F, D[Q[:, :, None], Q[:, None, :]])
        if L is not None:
            E[s:s + chunk] += L[np.arange(n)[None], Q].sum(1)
    return E


def qap_cost(F, D, perm):
    perm = np.asarray(perm)
    return float((F * D[np.ix_(perm, perm)]).sum())

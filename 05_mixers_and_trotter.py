"""Mixer checks: helper-qubit identity, one Trotter pass vs the exact walk, thinned mixers."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import os

import numpy as np
import pandas as pd

from common import OUT, eight_item_set, load_angles
from qapqw.space import energy, space, item_swap_neighbours
from qapqw.quantum import norm_exact, fw_published_params
from qapqw.circuits import verify_helper_qubit_partial_swap, round_robin, trotter_mixer

print("helper-qubit partial swap, max deviation:", verify_helper_qubit_partial_swap())
TH = load_angles()[6]
nb, rr = item_swap_neighbours(8), round_robin(8)
_, PUB8 = fw_published_params(8)


def ours_trotter(E, th, p, k=7):
    En = norm_exact(E)
    psi = np.full(len(E), len(E) ** -0.5, complex)
    for l, (g, b) in enumerate(zip(th[:p], th[p:])):
        rounds = [rr[(l * k + r) % len(rr)] for r in range(min(k, len(rr)))]
        psi = trotter_mixer(psi * np.exp(-1j * g * En), b / np.sqrt(28), nb, rounds)
    pr = np.abs(psi) ** 2
    return pr / pr.sum()


def nv_trotter(E, par, p, k=7):
    g, t, b = par
    Ez = (E - E.mean()) / E.std()
    psi = np.full(len(E), len(E) ** -0.5, complex)
    for l, (gi, ti) in enumerate(zip(np.linspace(b * g, g, p), np.linspace(t, b * t, p))):
        rounds = [rr[(l * k + r) % len(rr)] for r in range(min(k, len(rr)))]
        psi = trotter_mixer(psi * np.exp(-1j * gi * Ez), ti, nb, rounds)
    pr = np.abs(psi) ** 2
    return pr / pr.sum()


rows = []
for fam, name, seed, (F, D, L) in eight_item_set(blocks=(0, 1, 2)):
    E = energy(F, D, L)
    opt = E <= E.min() + 1e-9
    rows.append(dict(family=fam, instance=name, seed=seed,
                     ours_d6_trotter1=1 / ours_trotter(E, TH, 6)[opt].sum(),
                     nv_published_p17_trotter1=1 / nv_trotter(E, PUB8, 17)[opt].sum()))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "trotter_check.csv"), index=False)
print("Thinned mixers (k < 7 rounds per layer) need angles retrained per k; see results/paper/thinned_mixer.csv.")

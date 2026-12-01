"""Gate counts and the global depolarising noise model applied to the saved noiseless results."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import numpy as np
import pandas as pd

from common import ROOT
from qapqw.circuits import mixer_cnots_helper, mixer_cnots_termwise, noisy_expected_samples, break_even_eps
from qapqw.stats import gmean

for n in (8, 9):
    print(f"n={n}: mixer CNOTs/layer helper {mixer_cnots_helper(n)}, term-wise {mixer_cnots_termwise(n, 12)} (12/term) "
          f"or {mixer_cnots_termwise(n, 48)} (48/term); dense cost layer {n * n * (n - 1) ** 2}; qubits {n * n} + {n // 2}")
T = pd.read_csv(f"{ROOT}/results/paper/noise_methods_n8.csv")
for col, p in [("ours_p6_k7", 6), ("nv_p6_k7", 6), ("nv_p10_k7", 10), ("nv_p17_k7", 17)]:
    G = p * (T.cost_layer.values + mixer_cnots_helper(8))
    eff = {e: gmean(noisy_expected_samples(T[col].values, G, e)) for e in (0, 1e-5, 3e-5, 1e-4)}
    be = np.array([break_even_eps(q, g, s) for q, g, s in zip(T[col].values, G, T.sa.values)])
    print(col, {k: round(v, 1) for k, v in eff.items()}, f"break-even vs SA {gmean(be[~np.isnan(be)]):.1e} "
          f"({int((~np.isnan(be)).sum())}/36 won without noise)")

"""45 synthetic instances (n = 7, 8, 9; 3 families; seeds 0-4): QAOA depths 3-6 (exact
normalisation), SA, restarted local search, robust tabu search and landscape measures.
Runtime: about an hour, dominated by n = 9."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import os

import numpy as np
import pandas as pd

from common import OUT, inst, load_angles
from qapqw.space import energy, space
from qapqw.quantum import norm_exact, qaoa_probs
from qapqw.classical import simulated_annealing, restarted_local_search, robust_tabu_search, ruggedness

ANG = load_angles()
rows = []
for n in (7, 8, 9):
    A = space(n)[3]
    for k in ("dataco", "random_tai", "grid_sparse"):
        for sd in range(5):
            E = energy(*inst(k, n, sd))
            opt = E <= E.min() + 1e-9
            En = norm_exact(E)
            corr_len, lo = ruggedness(E, A, np.random.default_rng(sd))
            row = dict(n=n, kind=k, seed=sd, n_optimal=int(opt.sum()), local_optima=lo, corr_len=corr_len)
            for p in (3, 4, 5, 6):
                row[f"qaoa_p{p}"] = 1 / qaoa_probs(En, A, ANG[p], p)[opt].sum()
            row["sa"] = simulated_annealing(E, A, opt, np.random.default_rng(10 + sd))
            row["ls_median"], row["ls_mean"] = restarted_local_search(E, A, opt, np.random.default_rng(20 + sd))
            row["tabu_median"], row["tabu_mean"] = robust_tabu_search(E, opt, n, np.random.default_rng(40 + sd))
            rows.append(row)
        print(n, k, "done", flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "synthetic_benchmark.csv"), index=False)

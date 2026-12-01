"""24 eight-item subproblems of 8 QAPLIB instances: depth-6 QAOA with exact and sampled (m = 10,
charged) normalisation, SA, restarted local search and robust tabu search."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import os

import numpy as np
import pandas as pd

from common import OUT, qaplib_dir, load_angles
from qapqw.instances import qaplib_blocks
from qapqw.space import energy, space, index_of
from qapqw.quantum import norm_exact, qaoa_probs
from qapqw.classical import simulated_annealing, restarted_local_search, robust_tabu_search

TH = load_angles()[6]
A = space(8)[3]
rows = []
for name, blk, S, F, D, L in qaplib_blocks(qaplib_dir()):
    E = energy(F, D, L)
    opt = E <= E.min() + 1e-9
    nbmin = np.minimum.reduceat(E[A.indices], A.indptr[:-1])
    row = dict(instance=name, block=blk, block_items=" ".join(map(str, S)), n_optimal=int(opt.sum()),
               block_local_optima=int(np.sum(E <= nbmin + 1e-9)),
               block_improves=bool(E.min() < E[index_of(np.arange(8))] - 1e-9),
               qaoa_exact_norm=1 / qaoa_probs(norm_exact(E), A, TH, 6)[opt].sum())
    for m in (10, 20, 50, 200):                     # 5 independent normalisation draws, geometric mean
        vals = []
        for rep in range(5):
            s = E[np.random.default_rng(5000 + 97 * m + rep + 10 * blk).integers(len(E), size=m)]
            mu, sd = s.mean(), max(s.std(), 1e-12)
            En = np.minimum((E - mu) / sd, np.quantile((s - mu) / sd, 0.9))
            vals.append(1 / qaoa_probs(En, A, TH, 6)[opt].sum())
        row[f"shots_m{m}"] = float(np.exp(np.mean(np.log(vals))))
        row[f"charged_m{m}"] = row[f"shots_m{m}"] + m
    row["sa"] = simulated_annealing(E, A, opt, np.random.default_rng(blk))
    row["ls_median"], row["ls_mean"] = restarted_local_search(E, A, opt, np.random.default_rng(10 + blk))
    row["tabu_median"], row["tabu_mean"] = robust_tabu_search(E, opt, 8, np.random.default_rng(30 + blk))
    rows.append(row)
    print(name, blk, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "qaplib_benchmark.csv"), index=False)

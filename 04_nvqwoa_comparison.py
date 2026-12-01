"""QAOA vs NV-QWOA: (a) 20 shared 8-item instances, (b) Freeland-Wang reproduction,
(c) equal training objective and normalisation on the 36-instance set."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from common import OUT, eight_item_set, training_instances, load_angles
from qapqw.instances import freeland_wang_instance
from qapqw.space import energy, space
from qapqw.quantum import norm_exact, qaoa_probs, nvqwoa_probs, fw_published_params, train_nvqwoa

TH = load_angles()[6]
A7, A8 = space(7)[3], space(8)[3]
train = [(E, E <= E.min() + 1e-9) for E in (energy(*x) for x in training_instances(7))]
NV = {p: train_nvqwoa(train, A7, p, [np.array([-1.761, 0.2046, 0.5247]), np.array([1.0, 0.12, 0.5])])
      for p in (6, 10, 17)}
_, PUB8 = fw_published_params(8)
rows = []
for fam, name, seed, (F, D, L) in eight_item_set(blocks=(0, 1, 2)):
    E = energy(F, D, L)
    opt = E <= E.min() + 1e-9
    row = dict(family=fam, instance=name, seed=seed, ours_d6=1 / qaoa_probs(norm_exact(E), A8, TH, 6)[opt].sum())
    for p in (6, 10, 17):
        row[f"nv_transfer_p{p}"] = 1 / nvqwoa_probs(E, A8, NV[p], p)[opt].sum()
    row["nv_published_p17"] = 1 / nvqwoa_probs(E, A8, PUB8, 17)[opt].sum()
    if seed == 0 or fam != "qaplib":                # per-instance tuning (uses the known optimum)
        r = minimize(lambda x: -np.log(nvqwoa_probs(E, A8, x, 6)[opt].sum() + 1e-300), NV[6],
                     method="Nelder-Mead", options={"maxiter": 30})
        row["nv_tuned_p6"] = float(min(np.exp(r.fun), row["nv_transfer_p6"]))
    rows.append(row)
    print(name, seed, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "nvqwoa_comparison.csv"), index=False)

fw = []
for n in (5, 6, 7, 8):
    p, par = fw_published_params(n)
    A = space(n)[3]
    osp = []
    for s in range(30):
        E = energy(*freeland_wang_instance(n, s))
        osp.append(nvqwoa_probs(E, A, par, p)[E <= E.min() + 1e-9].sum())
    fw.append(dict(n=n, depth=p, mean_osp_published_params=float(np.mean(osp))))
pd.DataFrame(fw).to_csv(os.path.join(OUT, "fw_reproduction.csv"), index=False)
print(pd.DataFrame(fw))

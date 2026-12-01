"""Train one QAOA angle set per depth (3-6) on three 7-item instances (CVaR 0.2, COBYLA, INTERP)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import json
import os

from common import ROOT, OUT, training_instances
from qapqw.space import energy, space
from qapqw.quantum import norm_exact, train_angles

A = space(7)[3]
train = [(norm_exact(energy(F, D, L)), A) for F, D, L in training_instances(7)]
ang = train_angles(train)
json.dump({p: list(map(float, th)) for p, th in ang.items()}, open(os.path.join(OUT, "angles_cvar.json"), "w"), indent=1)
print("saved", os.path.join(OUT, "angles_cvar.json"), "(the paper's angles are in results/angles_cvar.json)")

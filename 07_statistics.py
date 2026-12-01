"""Recompute the paper's headline statistics from the saved per-instance tables in results/paper."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import pandas as pd

from common import ROOT
from qapqw.stats import compare, median_shots

P = f"{ROOT}/results/paper"
S = pd.read_csv(f"{P}/metric_audit_synthetic.csv")
Q = pd.read_csv(f"{P}/metric_audit_qaplib.csv")
print("Synthetic, depth-6 QAOA (45 instances)")
print("  vs SA (expectations):", compare(S.qaoa_p6, S.sa))
print("  vs LS (means):", compare(S.qaoa_p6, S.ls_mean))
print("  vs LS (medians):", compare(median_shots(S.qaoa_p6), S.ls_median))
print("  vs tabu (medians):", compare(median_shots(S.qaoa_p6), S.tabu_median))
for k in ("random_tai", "grid_sparse", "dataco"):
    s = S[S.kind == k]
    print(f"  {k} vs SA:", compare(s.qaoa_p6, s.sa))
print("QAPLIB-derived subproblems, normalisation m = 10 charged (24 blocks; CIs resample source instances)")
for lbl, q, b in [("SA", Q.charged_m10, Q.sa), ("LS mean", Q.charged_m10, Q.ls_mean),
                  ("LS median", median_shots(Q.shots_m10) + 10, Q.ls_median),
                  ("tabu mean", Q.charged_m10, Q.tabu_mean), ("tabu median", median_shots(Q.shots_m10) + 10, Q.tabu_median)]:
    print(f"  vs {lbl}:", compare(q, b, clusters=Q.instance.values))

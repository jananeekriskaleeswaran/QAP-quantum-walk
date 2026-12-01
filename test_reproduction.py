"""Quick checks that the package reproduces saved per-instance results (runs in about a minute)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from common import ROOT, inst, load_angles, qaplib_dir  # noqa: E402
from qapqw.space import energy, space  # noqa: E402
from qapqw.quantum import norm_exact, qaoa_probs, nvqwoa_probs, fw_published_params  # noqa: E402
from qapqw.classical import simulated_annealing, restarted_local_search, robust_tabu_search  # noqa: E402
from qapqw.instances import qaplib_blocks  # noqa: E402
from qapqw.circuits import verify_helper_qubit_partial_swap  # noqa: E402

P = os.path.join(ROOT, "results", "paper")


def test_qaoa_and_baselines_n7():
    ref = pd.read_csv(f"{P}/qap_depth.csv").query("n == 7 and kind == 'random_tai' and seed == 0").iloc[0]
    aud = pd.read_csv(f"{P}/metric_audit_synthetic.csv").query("n == 7 and kind == 'random_tai' and seed == 0").iloc[0]
    E = energy(*inst("random_tai", 7, 0))
    opt = E <= E.min() + 1e-9
    A = space(7)[3]
    ang = load_angles()
    assert np.isclose(1 / qaoa_probs(norm_exact(E), A, ang[6], 6)[opt].sum(), ref.qaoa_p6, rtol=1e-6)
    assert np.isclose(simulated_annealing(E, A, opt, np.random.default_rng(10)), ref.sa)
    assert restarted_local_search(E, A, opt, np.random.default_rng(20))[0] == ref.ls_median
    assert robust_tabu_search(E, opt, 7, np.random.default_rng(40))[0] == aud.tabu_median


def test_qaplib_blocks_and_nvqwoa():
    blocks = pd.read_csv(f"{P}/qaplib_blocks.csv")
    h2h = pd.read_csv(f"{P}/head_to_head_nvqwoa_corrected.csv").set_index("instance")
    _, pub = fw_published_params(8)
    for name, blk, S, F, D, L in qaplib_blocks(qaplib_dir(), names=["nug12"]):
        assert " ".join(map(str, S)) == blocks.query("instance == 'nug12' and block == @blk").block_items.iloc[0]
        if blk == 0:
            E = energy(F, D, L)
            opt = E <= E.min() + 1e-9
            v = 1 / nvqwoa_probs(E, space(8)[3], pub, 17)[opt].sum()
            assert np.isclose(v, h2h.loc["qaplib_nug12", "nv_published_p17"], rtol=1e-6)


def test_helper_qubit_identity():
    assert verify_helper_qubit_partial_swap() < 1e-12

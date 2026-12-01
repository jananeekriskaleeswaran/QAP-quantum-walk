"""Shared paths and instance sets. Set QAPQW_DATA to the folder holding
DataCoSupplyChainDataset.csv and qaplib/*.dat (default: ./data)."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DATA = os.environ.get("QAPQW_DATA", os.path.join(ROOT, "data"))
OUT = os.path.join(ROOT, "results", "reproduced")
os.makedirs(OUT, exist_ok=True)

from qapqw.instances import load_dataco_cooccurrence, synthetic, qaplib_blocks, QAPLIB_NAMES  # noqa: E402

_X = None


def dataco_X():
    global _X
    if _X is None:
        _X = load_dataco_cooccurrence(os.path.join(DATA, "DataCoSupplyChainDataset.csv"))
    return _X


def inst(kind, n, seed):
    return synthetic(kind, n, seed, dataco_X() if kind == "dataco" else None)


def training_instances(n=7):
    """One training instance per family (seeds 100, 101, 102)."""
    return [inst(k, n, 100 + j) for j, k in enumerate(("dataco", "random_tai", "grid_sparse"))]


def qaplib_dir():
    return os.path.join(DATA, "qaplib")


def eight_item_set(blocks=(0,)):
    """The shared 8-item set: 3 seeds x 4 synthetic families + QAPLIB blocks (block 0 -> 20 instances;
    blocks 0, 1, 2 -> 36 instances)."""
    cases = [(k, k, s, inst(k, 8, s)) for k in ("random_tai", "grid_sparse", "dataco", "euclid_grid") for s in range(3)]
    for name, blk, S, F, D, L in qaplib_blocks(qaplib_dir()):
        if blk in blocks:
            cases.append(("qaplib", f"qaplib_{name}", blk, (F, D, L)))
    return cases


def load_angles(path=os.path.join(ROOT, "results", "angles_cvar.json")):
    return {int(k): np.array(v) for k, v in json.load(open(path)).items()}

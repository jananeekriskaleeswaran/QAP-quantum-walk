"""Statistics used in the paper."""
import numpy as np
from scipy.stats import wilcoxon


def gmean(x):
    return float(np.exp(np.log(np.asarray(x, float)).mean()))


def median_shots(expected):
    """Median number of shots of a geometric distribution with success probability 1/expected."""
    return np.ceil(np.log(0.5) / np.log1p(-1 / np.asarray(expected, float)))


def bootstrap_ci(ratios, B=5000, seed=0):
    rng = np.random.default_rng(seed)
    lx = np.log(np.asarray(ratios, float))
    bs = [lx[rng.integers(len(lx), size=len(lx))].mean() for _ in range(B)]
    return np.exp(np.percentile(bs, [2.5, 97.5]))


def cluster_bootstrap_ci(ratios, clusters, B=5000, seed=0):
    """Resample whole clusters (e.g. QAPLIB source instances)."""
    rng = np.random.default_rng(seed)
    lx = np.log(np.asarray(ratios, float))
    clusters = np.asarray(clusters)
    groups = {c: lx[clusters == c] for c in np.unique(clusters)}
    keys = np.array(list(groups))
    bs = [np.concatenate([groups[k] for k in rng.choice(keys, len(keys))]).mean() for _ in range(B)]
    return np.exp(np.percentile(bs, [2.5, 97.5]))


def compare(quantum, baseline, clusters=None):
    """Geometric-mean ratio, 95% CI, wins and paired Wilcoxon p on log values."""
    q, b = np.asarray(quantum, float), np.asarray(baseline, float)
    r = q / b
    ci = cluster_bootstrap_ci(r, clusters) if clusters is not None else bootstrap_ci(r)
    return dict(ratio=gmean(r), ci_lo=float(ci[0]), ci_hi=float(ci[1]), wins=int((r < 1).sum()), n=len(r),
                p=float(wilcoxon(np.log(q), np.log(b)).pvalue))

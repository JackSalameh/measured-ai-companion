"""Evaluation statistics for chapter 12 (Volume III): standard errors (naive, clustered, cluster bootstrap),
paired comparisons, the sample-size formula and its inverse (after Miller 2024), a sign-flip permutation test,
and the Holm, Benjamini-Hochberg and Benjamini-Yekutieli procedures."""
import math

import numpy as np
from scipy.stats import norm


def naive_se(s):
    s = np.asarray(s, float)
    return float(np.std(s) / math.sqrt(len(s)))           # population form, as in Miller's equation (2)


def clustered_se(s, clusters):
    """Miller (2024), equation (4): Var = Var_naive + sum_c sum_i sum_{j != i} (s_ic - m)(s_jc - m) / n^2."""
    s = np.asarray(s, float)
    clusters = np.asarray(clusters)
    n, m = len(s), s.mean()
    extra = 0.0
    for c in np.unique(clusters):
        u = s[clusters == c] - m
        extra += u.sum() ** 2 - (u ** 2).sum()
    return float(math.sqrt(naive_se(s) ** 2 + extra / n ** 2))


def cluster_bootstrap_se(s, clusters, reps, rng):
    """Resample whole clusters with replacement; the standard deviation of the resampled means."""
    s = np.asarray(s, float)
    clusters = np.asarray(clusters)
    ids = np.unique(clusters)
    sums = np.array([s[clusters == c].sum() for c in ids])
    sizes = np.array([(clusters == c).sum() for c in ids])
    pick = rng.integers(0, len(ids), size=(reps, len(ids)))
    means = sums[pick].sum(axis=1) / sizes[pick].sum(axis=1)
    return float(means.std(ddof=1))


def paired_se(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    return float(np.std(d) / math.sqrt(len(d)))


def unpaired_se(a, b):
    return float(math.sqrt(naive_se(a) ** 2 + naive_se(b) ** 2))


def z(p):
    """Upper p quantile of the standard normal (z_p in Miller's notation)."""
    return float(norm.isf(p))


def sample_size(omega2, delta, alpha=0.05, power=0.80):
    """Miller (2024), equation (9) with one answer per question (sigma terms 0): n = (z_{a/2} + z_b)^2 omega^2 / delta^2."""
    return (z(alpha / 2) + z(1 - power)) ** 2 * omega2 / delta ** 2


def mde(omega2, n, alpha=0.05, power=0.80):
    """Miller (2024), equation (10): delta = (z_{a/2} + z_b) sqrt(omega^2 / n)."""
    return (z(alpha / 2) + z(1 - power)) * math.sqrt(omega2 / n)


def signflip_p(a, b, reps, rng):
    """Two-sided paired permutation test: flip the sign of each question's difference at random."""
    d = np.asarray(a, float) - np.asarray(b, float)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(reps, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float((1 + np.sum(null >= obs - 1e-12)) / (reps + 1))


def holm(p, alpha=0.05):
    """Step-down: compare the i-th smallest p-value with alpha/(m - i + 1); stop at the first failure."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    rej = np.zeros(m, bool)
    for i, k in enumerate(order):
        if p[k] <= alpha / (m - i):
            rej[k] = True
        else:
            break
    return rej


def bh(p, q=0.05):
    """Step-up: find the largest i with p_(i) <= i q / m and reject the i smallest p-values."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    ok = [i for i in range(1, m + 1) if p[order[i - 1]] <= i * q / m]
    rej = np.zeros(m, bool)
    if ok:
        rej[order[:max(ok)]] = True
    return rej


def by(p, q=0.05):
    """Benjamini-Yekutieli: Benjamini-Hochberg with q divided by 1 + 1/2 + ... + 1/m; valid under any dependence."""
    m = len(p)
    return bh(p, q / sum(1.0 / i for i in range(1, m + 1)))


def clustered_paired_se(a, b, clusters):
    """Clustered standard error of the mean paired difference (Miller 2024, eq. 8)."""
    return clustered_se(np.asarray(a, float) - np.asarray(b, float), clusters)

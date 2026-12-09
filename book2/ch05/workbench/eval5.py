"""eval5: curves, areas, calibration and intervals for chapter 5 (Volume II). NumPy and SciPy only.

Conventions. Scores: larger means "more likely positive". Labels y: 1 positive, 0 negative.
Every random draw comes from the series generator Rng, so results are the same on every computer.
"""
import math
import pathlib
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "ch04" / "workbench"))
import nn  # noqa: E402

Rng = nn.Rng


# ---------- curves and areas ----------
def roc_points(y, s):
    """(FPR, TPR) after each distinct threshold, from the highest score down; ties enter together.
    Starts at (0, 0) and ends at (1, 1)."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]     # last index of each run of equal scores
    tp, fp = np.cumsum(y)[last], np.cumsum(1 - y)[last]
    P, N = y.sum(), len(y) - y.sum()
    return np.r_[0, fp / N], np.r_[0, tp / P], np.r_[np.inf, s[last]]


def auc_trapezoid(fpr, tpr):
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def auc_rank(y, s):
    """Probability that a random positive scores above a random negative, ties counting 1/2 (direct count)."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    pos, neg = np.sort(s[y == 1]), np.sort(s[y == 0])
    below = np.searchsorted(neg, pos, side="left")
    equal = np.searchsorted(neg, pos, side="right") - below
    return float((below.sum() + 0.5 * equal.sum()) / (len(pos) * len(neg)))


def pr_points(y, s):
    """(recall, precision) after each distinct threshold, from the highest score down."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[last]
    k = last + 1
    return tp / y.sum(), tp / k


def average_precision(y, s):
    """Sum over thresholds of (increase in recall) x precision: the step-wise area, no interpolation."""
    r, p = pr_points(y, s)
    return float(np.sum(np.diff(np.r_[0, r]) * p))


def precision_at_prevalence(tpr, fpr, pi):
    """Precision a detector with these rates would have where a fraction pi of cases are positive (Bayes)."""
    num = pi * tpr
    den = num + (1 - pi) * fpr
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


# ---------- calibration ----------
def softmax(z, T=1.0):
    z = np.asarray(z, dtype=float) / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def reliability(conf, correct, M=10):
    """Equal-width bins on (0, 1]: per bin (count, mean confidence, accuracy). Bin m holds conf in ((m-1)/M, m/M]."""
    conf, correct = np.asarray(conf), np.asarray(correct, dtype=float)
    idx = np.clip(np.ceil(conf * M).astype(int) - 1, 0, M - 1)
    rows = []
    for m in range(M):
        s = idx == m
        rows.append((int(s.sum()), float(conf[s].mean()) if s.any() else float("nan"),
                     float(correct[s].mean()) if s.any() else float("nan")))
    return rows


def ece(conf, correct, M=10):
    """Expected calibration error: sum over bins of (bin size / n) x |accuracy - mean confidence|."""
    n = len(conf)
    return float(sum(c / n * abs(a - m) for c, m, a in reliability(conf, correct, M) if c))


def nll(z, y, T=1.0):
    p = softmax(z, T)
    return float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-300)))


def fit_temperature(z, y, lo=0.01, hi=100.0):
    """Temperature T > 0 minimizing the mean negative log-likelihood, by golden-section search on log T."""
    a, b = math.log(lo), math.log(hi)
    gr = (math.sqrt(5) - 1) / 2
    c, d = b - gr * (b - a), a + gr * (b - a)
    for _ in range(100):
        if nll(z, y, math.exp(c)) < nll(z, y, math.exp(d)):
            b = d
        else:
            a = c
        c, d = b - gr * (b - a), a + gr * (b - a)
    return math.exp((a + b) / 2)


# ---------- intervals ----------
def balanced(y, p):
    return float(np.mean([np.mean(p[y == c] == c) for c in np.unique(y)]))


def bootstrap(stat, n_units, B, seed):
    """Percentile bootstrap: stat(idx) evaluated on B resamples of unit indices drawn with replacement.
    Returns the sorted replicates."""
    g = Rng(seed)
    reps = [stat(np.array([g.index(n_units) for _ in range(n_units)])) for _ in range(B)]
    return np.sort(np.array(reps))


def percentile(reps, level=0.95):
    """The (1-level)/2 and (1+level)/2 empirical quantiles (type 1: the k-th smallest, k = ceil(q B))."""
    B = len(reps)
    lo = reps[max(0, math.ceil((1 - level) / 2 * B) - 1)]
    hi = reps[min(B - 1, math.ceil((1 + level) / 2 * B) - 1)]
    return float(lo), float(hi)


def clopper_pearson(k, n, level=0.95):
    a = 1 - level
    lo = 0.0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


def wilson(k, n, z=1.959964):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def boot_binomial_exact(k, n, level=0.95):
    """The percentile bootstrap interval of a proportion k/n with infinitely many resamples: the resampled count
    is Binomial(n, k/n), so its quantiles give the interval exactly, with no random draws."""
    if k in (0, n):
        return k / n, k / n
    d = stats.binom(n, k / n)
    return float(d.ppf((1 - level) / 2) / n), float(d.ppf((1 + level) / 2) / n)


def coverage(method, n, p, level=0.95):
    """Exact probability that the interval method(k, n) contains p when k ~ Binomial(n, p)."""
    tot = 0.0
    for k in range(n + 1):
        lo, hi = method(k, n) if method is not boot_binomial_exact else method(k, n, level)
        if lo <= p <= hi:
            tot += stats.binom.pmf(k, n, p)
    return float(tot)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar test on the discordant counts b and c: binomial(b + c, 1/2)."""
    n = b + c
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5)))

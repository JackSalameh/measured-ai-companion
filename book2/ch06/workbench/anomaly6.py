"""anomaly6: first-digit test, robust z-score and an isolation forest (chapter 6, Volume II). NumPy, SciPy and
the series generator Rng only."""
import math
import pathlib
import sys

import numpy as np
from scipy import stats

RNG_PATH = next(q for q in pathlib.Path(__file__).resolve().parents if (q / "workbench" / "data").is_dir()) / "workbench" / "data" / "rng.py"
sys.path.insert(0, str(RNG_PATH.parent))
from rng import Rng  # noqa: E402

BENFORD = np.array([math.log10(1 + 1 / d) for d in range(1, 10)])


def first_digit(x):
    """First significant digit of each nonzero value, from its scientific notation (0.0314 -> 3)."""
    return np.array([int(f"{abs(v):e}"[0]) for v in x if v != 0])


def first_digit_test(x):
    """Counts of digits 1..9, Benford expected counts, chi-square statistic, p-value (8 degrees of freedom),
    and the mean absolute deviation between observed and Benford proportions."""
    d = first_digit(x)
    obs = np.array([np.sum(d == k) for k in range(1, 10)])
    exp = BENFORD * len(d)
    chi2 = float(np.sum((obs - exp) ** 2 / exp))
    return obs, exp, chi2, float(stats.chi2.sf(chi2, 8)), float(np.mean(np.abs(obs / len(d) - BENFORD)))


def robust_z(x):
    """Modified z-score of Iglewicz and Hoaglin: 0.6745 (x - median) / MAD."""
    x = np.asarray(x, dtype=float)
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return 0.6745 * (x - med) / mad


def c(n):
    """Average path length of an unsuccessful search in a binary search tree of n points (Liu et al. 2008)."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2 * (math.log(n - 1) + 0.5772156649) - 2 * (n - 1) / n


class IsolationForest:
    """Isolation forest: t random trees, each on a subsample of psi points drawn without replacement, grown to
    height ceil(log2 psi). Score s = 2^(-E[h(x)] / c(psi)); close to 1 = easy to isolate."""

    def __init__(self, t=100, psi=256, seed=6603):
        self.t, self.psi, self.g = t, psi, Rng(seed)

    def _grow(self, X, e, limit):
        if e >= limit or len(X) <= 1:
            return ("leaf", len(X))
        q = self.g.index(X.shape[1])
        lo, hi = X[:, q].min(), X[:, q].max()
        if lo == hi:
            return ("leaf", len(X))
        p = self.g.uniform(lo, hi)
        left = X[:, q] < p
        return ("node", q, p, self._grow(X[left], e + 1, limit), self._grow(X[~left], e + 1, limit))

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        limit = math.ceil(math.log2(self.psi))
        self.trees = []
        for _ in range(self.t):
            idx = list(range(len(X)))
            for i in range(self.psi):                       # partial Fisher-Yates: psi points without replacement
                j = i + self.g.index(len(idx) - i)
                idx[i], idx[j] = idx[j], idx[i]
            self.trees.append(self._grow(X[idx[:self.psi]], 0, limit))
        return self

    def _path(self, x, node, e):
        while node[0] == "node":
            _, q, p, left, right = node
            node = left if x[q] < p else right
            e += 1
        return e + c(node[1])

    def score(self, X):
        X = np.asarray(X, dtype=float)
        h = np.array([[self._path(x, tr, 0) for tr in self.trees] for x in X]).mean(1)
        return 2.0 ** (-h / c(self.psi))

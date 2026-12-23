"""Canary statistics for chapter 11: a two-proportion z test, the normal-mixture sequential test (mSPRT) with a
plug-in variance, and Bernoulli monitors for a silent change (p-chart and CUSUM). All simulation is on binomial
counts per look, so no per-ticket arrays are needed."""
import math

import numpy as np

Z975 = 1.959963984540054          # two-sided 5% critical value of the standard normal


def zstat(x0, n0, x1, n1):
    """Pooled two-proportion z statistic (candidate minus baseline); arrays allowed."""
    p = (x0 + x1) / (n0 + n1)
    v = p * (1 - p) * (1 / n0 + 1 / n1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(v > 0, (x1 / n1 - x0 / n0) / np.sqrt(np.where(v > 0, v, 1)), 0.0)


def msprt_lr(x0, n0, x1, n1, tau):
    """Mixture likelihood ratio for D = p1_hat - p0_hat ~ N(theta, v), mixing theta ~ N(0, tau^2):
    sqrt(v/(v+tau^2)) * exp(tau^2 D^2 / (2 v (v+tau^2))), with v from the arms' own plug-in variances."""
    p0, p1 = x0 / n0, x1 / n1
    v = p0 * (1 - p0) / n0 + p1 * (1 - p1) / n1
    v = np.maximum(v, 1e-12)
    d = p1 - p0
    return np.sqrt(v / (v + tau ** 2)) * np.exp(tau ** 2 * d ** 2 / (2 * v * (v + tau ** 2)))


def simulate(p0, p1, n0_per_look, n1_per_look, looks, runs, rng, tau, alpha=0.05):
    """Cumulative binomial counts at each look for `runs` experiments. Returns, per run, the first look at which
    each procedure rejects (or -1): fixed horizon (last look only), peeking z test (every look), mSPRT (every look)."""
    x0 = np.cumsum(rng.binomial(n0_per_look, p0, size=(runs, looks)), axis=1)
    x1 = np.cumsum(rng.binomial(n1_per_look, p1, size=(runs, looks)), axis=1)
    k = np.arange(1, looks + 1)
    n0, n1 = n0_per_look * k, n1_per_look * k
    z = zstat(x0, n0, x1, n1)
    lr = msprt_lr(x0, n0, x1, n1, tau)

    def first(mask):
        hit = mask.any(axis=1)
        return np.where(hit, mask.argmax(axis=1), -1)
    fixed = np.where(np.abs(z[:, -1]) >= Z975, looks - 1, -1)
    return {"fixed": fixed, "peek": first(np.abs(z) >= Z975), "msprt": first(lr >= 1 / alpha),
            "msprt_up": first((lr >= 1 / alpha) & (x1 / n1 > x0 / n0))}


def llr_increment(x, n, p0, p1):
    return x * math.log(p1 / p0) + (n - x) * math.log((1 - p1) / (1 - p0))


def cusum_alarm(counts, n, p0, p1, h):
    """First index at which the Bernoulli CUSUM (log-likelihood-ratio form, Page 1954) reaches h; -1 if never."""
    s = 0.0
    a, b = math.log(p1 / p0), math.log((1 - p1) / (1 - p0))
    for t, x in enumerate(counts):
        s = max(0.0, s + x * a + (n - x) * b)
        if s >= h:
            return t
    return -1


def cusum_alarms_matrix(counts, n, p0, p1, h):
    """Vectorized over rows: first alarm index per row, -1 if none."""
    a, b = math.log(p1 / p0), math.log((1 - p1) / (1 - p0))
    s = np.zeros(counts.shape[0])
    out = np.full(counts.shape[0], -1)
    for t in range(counts.shape[1]):
        s = np.maximum(0.0, s + counts[:, t] * a + (n - counts[:, t]) * b)
        new = (s >= h) & (out < 0)
        out[new] = t
    return out


def pchart_ucl(p0, n, k=3.0):
    return p0 + k * math.sqrt(p0 * (1 - p0) / n)

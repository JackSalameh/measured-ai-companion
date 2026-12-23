"""scalekit: the toy world of chapter 1 (Volume III), in NumPy.

A synthetic "language" whose true next-token probabilities are known exactly, a family of
low-rank models of growing size, training on counts, the exact expected loss of a model against the
true source, and the fit of the parametric scaling law L(N, D) = E + A / N^alpha + B / D^beta.

Rules kept from Volumes I and II: every random number comes from the series generator Rng
(workbench/data/rng.py), never from NumPy; NumPy and SciPy do the arithmetic in float64.
"""
import math
import pathlib
import sys

import numpy as np
from scipy.optimize import minimize

DATA = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "workbench" / "data").is_dir()) / "workbench" / "data"
sys.path.insert(0, str(DATA))
from rng import Rng  # noqa: E402

K, V = 1024, 64          # contexts, vocabulary
ZIPF_S = 1.1             # context frequencies fall like 1 / (rank)^s
SPECTRUM = 1.0           # strength of the k-th hidden direction falls like 1 / k^SPECTRUM
SCALE = 80.0             # sharpness of the true next-token distributions


def normals(g, n, sd=1.0):
    return np.array([g.normal(0.0, sd) for _ in range(n)])


def uniforms(g, n):
    return np.array([g.uniform() for _ in range(n)])


def log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def softmax(z):
    return np.exp(log_softmax(z))


def make_source(seed=3101):
    """pi[c]: how often context c occurs; P[c, v]: true probability of token v after context c."""
    g = Rng(seed)
    pi = 1.0 / np.arange(1, K + 1) ** ZIPF_S
    pi /= pi.sum()
    U = normals(g, K * V).reshape(K, V) / math.sqrt(V)
    W = normals(g, V * V).reshape(V, V) / math.sqrt(V)
    sig = 1.0 / np.arange(1, V + 1) ** SPECTRUM
    P = softmax(SCALE * (U * sig) @ W)
    return pi, P


def entropy_floor(pi, P):
    """Irreducible loss in nats: the expected entropy of the true next-token distribution."""
    return float(-(pi[:, None] * P * np.log(P)).sum())


def sample_counts(pi, P, n, g, chunk=2 ** 18):
    """n independent (context, next token) pairs drawn from the source, returned as a K x V count matrix.
    Drawn in chunks of 2^18 pairs: within a chunk, all contexts first, then all next tokens."""
    cpi, cdf = np.cumsum(pi), np.cumsum(P, axis=1)
    counts = np.zeros((K, V))
    for start in range(0, n, chunk):
        m = min(chunk, n - start)
        c = np.searchsorted(cpi, uniforms(g, m), side="right").clip(0, K - 1)
        v = (cdf[c] < uniforms(g, m)[:, None]).sum(axis=1).clip(0, V - 1)
        np.add.at(counts, (c, v), 1.0)
    return counts


def n_params(r):
    """Parameters of the rank-r model: a context table K x r, an output table r x V and V biases."""
    return r * (K + V) + V


def expected_loss(pi, P, logQ):
    """Exact expected cross-entropy (nats) of a model's log-probabilities against the true source."""
    return float(-(pi[:, None] * P * logQ).sum())


def train(counts, val_counts, r, g, steps=1500, lr=0.05):
    """Full-batch Adam on the count-weighted cross-entropy; returns the parameters with the lowest
    validation loss (early stopping), as log-probabilities. Logits = A @ B + b, with A: K x r, B: r x V."""
    A = normals(g, K * r, 0.01).reshape(K, r)
    B = normals(g, r * V, 0.01).reshape(r, V)
    b = np.zeros(V)
    n, nv = counts.sum(), val_counts.sum()
    rows = counts.sum(axis=1, keepdims=True)
    params = [A, B, b]
    m = [np.zeros_like(x) for x in params]
    s = [np.zeros_like(x) for x in params]
    best = (math.inf, None)
    for t in range(1, steps + 1):
        logQ = log_softmax(A @ B + b)
        Q = np.exp(logQ)
        vl = float(-(val_counts * logQ).sum() / nv)
        if vl < best[0]:
            best = (vl, (A.copy(), B.copy(), b.copy()))
        G = (rows * Q - counts) / n                  # gradient of the mean loss w.r.t. the logits
        grads = [G @ B.T, A.T @ G, G.sum(axis=0)]
        for i, (x, gr) in enumerate(zip(params, grads)):
            m[i] = 0.9 * m[i] + 0.1 * gr
            s[i] = 0.999 * s[i] + 0.001 * gr * gr
            x -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(s[i] / (1 - 0.999 ** t)) + 1e-8)
    A, B, b = best[1]
    return log_softmax(A @ B + b)


def huber(x, delta=1e-3):
    a = np.abs(x)
    return np.where(a <= delta, 0.5 * x * x, delta * (a - 0.5 * delta))


def fit_law(N, D, L):
    """Fit log L = LSE(a - alpha log N, b - beta log D, e) with a Huber loss on the log residual, as
    Hoffmann et al. (2022, Approach 3) do; several starting points, best kept. Returns E, A, B, alpha, beta."""
    lN, lD, lL = np.log(N), np.log(D), np.log(L)

    def obj(p):
        a, b, e, al, be = p
        pred = np.logaddexp(np.logaddexp(a - al * lN, b - be * lD), e)
        return huber(pred - lL).sum()

    best = None
    for a0 in (0.0, 5.0, 10.0):
        for b0 in (0.0, 5.0, 10.0):
            for e0 in (-1.0, 0.0, 1.0):
                for al0 in (0.2, 0.5):
                    for be0 in (0.2, 0.5):
                        res = minimize(obj, [a0, b0, e0, al0, be0], method="L-BFGS-B")
                        if best is None or res.fun < best.fun:
                            best = res
    # Polish: the objective is very flat near its minimum and L-BFGS-B can stop early there (found by the
    # MATLAB cross-check, L-546), so a tight Nelder-Mead run finishes from the best start.
    best = minimize(obj, best.x, method="Nelder-Mead",
                    options=dict(xatol=1e-12, fatol=1e-16, maxiter=200000, maxfev=200000))
    a, b, e, al, be = best.x
    return math.exp(e), math.exp(a), math.exp(b), al, be


def law(N, D, E, A, B, al, be):
    return E + A / N ** al + B / D ** be

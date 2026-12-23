"""Chapter 8 (Volume III): attribution and probing tools for the 1-D bearing network of Volume II, chapter 4.

Gradients of one output logit with respect to the input are computed by running the network's own backward
pass (Volume II's nn module) with a one-hot output gradient. Integrated gradients (Sundararajan et al. 2017):
IG_i(x) = (x_i - x'_i) * mean over k of dF/dx_i at x' + a_k (x - x'), with the midpoint rule a_k = (k - 1/2)/m."""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
CH07 = HERE.parents[1] / "ch07" / "workbench"
sys.path.insert(0, str(CH07))
import edge7 as E  # noqa: E402
import shift7 as S  # noqa: E402

cnn, nn = E.cnn, E.nn


def logits(net, X, batch=256):
    return np.concatenate([net.forward(X[i:i + batch]) for i in range(0, len(X), batch)])


def grad(net, X, c):
    """dF_c/dx for each row of X (shape B, 1, L); c is an int or an array of class indices."""
    out = net.forward(X)
    d = np.zeros_like(out)
    d[np.arange(len(X)), c] = 1.0
    for layer in reversed(net.layers):
        d = layer.backward(d)
    return d


def integrated_gradients(net, X, c, m=64, baseline=None, batch=64):
    base = np.zeros_like(X) if baseline is None else baseline
    c = np.broadcast_to(np.asarray(c), (len(X),))
    total = np.zeros_like(X)
    for k in range(m):
        a = (k + 0.5) / m
        Z = base + a * (X - base)
        for i in range(0, len(X), batch):
            total[i:i + batch] += grad(net, Z[i:i + batch], c[i:i + batch])
    return (X - base) * total / m


def completeness_error(net, X, c, A, baseline=None):
    base = np.zeros_like(X) if baseline is None else baseline
    idx = np.arange(len(X))
    diff = logits(net, X)[idx, c] - logits(net, base)[idx, c]
    return np.abs(A.reshape(len(X), -1).sum(1) - diff) / np.abs(diff)


def randomize(net, which, seed=8101):
    """Cascading randomization (Adebayo et al. 2018): replace the parameters of the named layers, from the
    output down, with those of a freshly initialized network (same initialization as for training)."""
    fresh = cnn.make(seed)
    idx = {"dense": [6], "conv2": [6, 3], "conv1": [6, 3, 0]}[which]
    for i in idx:
        for k in net.layers[i].p:
            net.layers[i].p[k] = fresh.layers[i].p[k].copy()
    return net


def copy_net(net):
    new = cnn.make(711)
    for a, b in zip(new.layers, net.layers):
        for k in getattr(b, "p", {}):
            a.p[k] = b.p[k].copy()
    return new


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def hidden(net, X, batch=256):
    """The 16 values after global average pooling (the dense layer's input)."""
    out = []
    for i in range(0, len(X), batch):
        h = X[i:i + batch]
        for layer in net.layers[:6]:
            h = layer.forward(h)
        out.append(h)
    return np.concatenate(out)


def logistic_probe(Htr, ytr, Hte, k, lam=1e-3, steps=3000, lr=0.5):
    """Multinomial logistic regression on standardized features, full-batch gradient descent, L2 penalty lam."""
    mu, sd = Htr.mean(0), Htr.std(0) + 1e-9
    A, B = (Htr - mu) / sd, (Hte - mu) / sd
    W = np.zeros((A.shape[1], k))
    b = np.zeros(k)
    Y = np.eye(k)[ytr]
    for _ in range(steps):
        Z = A @ W + b
        Z -= Z.max(1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / len(A)
        W -= lr * (A.T @ G + lam * W)
        b -= lr * G.sum(0)
    return (A @ W + b).argmax(1), (B @ W + b).argmax(1)

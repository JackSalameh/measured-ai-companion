"""Chapter 8 (Volume III): the ReLU-output toy model of superposition (Elhage et al. 2022) and a sparse
autoencoder, in NumPy with hand-written gradients.

Toy model: h = W x (W is m x n), x' = ReLU(W^T W x + b); loss = mean over the batch of sum_i I_i (x_i - x'_i)^2.
Features: x_i = 0 with probability S, otherwise uniform on [0, 1].
Gradient (batch rows): with G = dL/dz for z = W^T W x + b,  dL/dW = H^T G + W G^T X,  dL/db = sum of G.
Feature dimensionality (Elhage et al.): D_i = ||W_i||^2 / sum_j (W_i_hat . W_j)^2.

Sparse autoencoder: c = ReLU(E (h - b_d) + b_e), h_hat = D c + b_d with unit-norm decoder columns;
loss = mean ||h - h_hat||^2 + lam * mean sum |c|."""
import numpy as np


def features(g, B, n, S):
    return np.where(g.random((B, n)) < S, 0.0, g.random((B, n)))


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps = params, lr, b1, b2, eps
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        for x, gr, m, v in zip(self.p, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * gr
            v *= self.b2
            v += (1 - self.b2) * gr * gr
            x -= self.lr * (m / (1 - self.b1 ** self.t)) / (np.sqrt(v / (1 - self.b2 ** self.t)) + self.eps)


def toy_loss_grad(W, b, X, I):
    H = X @ W.T
    Z = H @ W + b
    A = np.maximum(Z, 0.0)
    R = A - X
    loss = float(np.mean(np.sum(I * R * R, axis=1)))
    G = (2.0 * I * R / len(X)) * (Z > 0)
    return loss, H.T @ G + W @ G.T @ X, G.sum(0)


def train_toy(n, m, S, I, seed, steps=10000, B=1024, lr=1e-3):
    g = np.random.default_rng(seed)
    W = g.normal(0, np.sqrt(2.0 / (n + m)), (m, n))     # Xavier normal
    b = np.zeros(n)
    opt = Adam([W, b], lr)
    for _ in range(steps):
        _, gW, gb = toy_loss_grad(W, b, features(g, B, n, S), I)
        opt.step([gW, gb])
    Xe = features(np.random.default_rng(seed + 10_000), 20000, n, S)
    return W, b, toy_loss_grad(W, b, Xe, I)[0]


def dimensionality(W):
    norms = np.linalg.norm(W, axis=0)
    hat = W / np.maximum(norms, 1e-12)
    den = ((hat.T @ W) ** 2).sum(1)
    return np.where(norms > 1e-6, norms ** 2 / np.maximum(den, 1e-12), 0.0)


def sae_loss_grad(P, Hx, lam):
    E, be, D, bd = P
    U = (Hx - bd) @ E.T + be
    C = np.maximum(U, 0.0)
    Hh = C @ D.T + bd
    R = Hh - Hx
    n = len(Hx)
    loss = float(np.mean(np.sum(R * R, 1)) + lam * np.mean(np.sum(C, 1)))
    dHh = 2.0 * R / n
    dD = dHh.T @ C
    dbd = dHh.sum(0)
    dC = dHh @ D + lam / n
    dU = dC * (U > 0)
    dE = dU.T @ (Hx - bd)
    dbe = dU.sum(0)
    dbd = dbd - (dU @ E).sum(0)
    return loss, [dE, dbe, dD, dbd]


def train_sae(Hdata, d, lam, seed, steps=20000, B=1024, lr=1e-3):
    g = np.random.default_rng(seed)
    k = Hdata.shape[1]
    D = g.normal(0, 1, (k, d))
    D /= np.linalg.norm(D, axis=0)
    P = [D.T.copy(), np.zeros(d), D, Hdata.mean(0).copy()]
    opt = Adam(P, lr)
    for _ in range(steps):
        idx = g.integers(0, len(Hdata), B)
        _, grads = sae_loss_grad(P, Hdata[idx], lam)
        opt.step(grads)
        P[2] /= np.maximum(np.linalg.norm(P[2], axis=0), 1e-12)
    return P


def sae_codes(P, Hx):
    E, be, D, bd = P
    return np.maximum((Hx - bd) @ E.T + be, 0.0)


def topk_codes(P, Hx, k):
    """TopK sparse autoencoder codes (Gao et al. 2025): keep the k largest pre-activations, ReLU, zero the rest."""
    E, be, D, bd = P
    U = (Hx - bd) @ E.T + be
    keep = np.zeros_like(U, dtype=bool)
    np.put_along_axis(keep, np.argsort(-U, axis=1)[:, :k], True, axis=1)
    return np.where(keep & (U > 0), U, 0.0), keep & (U > 0)


def train_sae_topk(Hdata, d, k, seed, steps=20000, B=1024, lr=3e-3):
    g = np.random.default_rng(seed)
    D = g.normal(0, 1, (Hdata.shape[1], d))
    D /= np.linalg.norm(D, axis=0)
    P = [D.T.copy(), np.zeros(d), D, Hdata.mean(0).copy()]
    opt = Adam(P, lr)
    for _ in range(steps):
        Hx = Hdata[g.integers(0, len(Hdata), B)]
        E, be, Dm, bd = P
        C, mask = topk_codes(P, Hx, k)
        R = C @ Dm.T + bd - Hx
        dHh = 2.0 * R / B
        dC = dHh @ Dm
        dU = dC * mask
        opt.step([dU.T @ (Hx - bd), dU.sum(0), dHh.T @ C, dHh.sum(0) - (dU @ E).sum(0)])
        P[2] /= np.maximum(np.linalg.norm(P[2], axis=0), 1e-12)
    return P

"""trainkit: a tiny trainable transformer classifier in NumPy, with low-rank adapters (chapter 4, Volume III).

Model, for a batch of token sequences of length n (shapes: B = batch, n = length, d = width):
  X0 = E[tokens] + P                      embedding plus fixed sinusoidal positions (Volume II, chapter 7)
  Q, K, V = X0 Wq, X0 Wk, X0 Wv           one attention head, no layer normalization
  A = softmax(Q K^T / sqrt(d)),  X1 = X0 + A V Wo
  z = mean over positions of X1
  logits = relu(z W1 + b1) W2 + b2        a classification head; a model can hold several heads
Low-rank adapters (Hu et al. 2022) on any square projection W: W_eff = W + (alpha / r) Aw Bw, with Aw (d x r)
drawn from a Gaussian and Bw (r x d) set to zero, so the adapted model starts equal to the base model.
Gradients are written by hand and checked against finite differences (ex4_gradcheck.py).
All random numbers come from the series generator Rng.
"""
import math
import pathlib
import sys

import numpy as np

DATA = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "workbench" / "data").is_dir()) / "workbench" / "data"
sys.path.insert(0, str(DATA))
from rng import Rng  # noqa: E402

PROJ = ("Wq", "Wk", "Wv", "Wo")


def normals(g, shape, sd):
    n = int(np.prod(shape))
    return np.array([g.normal(0.0, sd) for _ in range(n)]).reshape(shape)


def sinusoidal(n, d):
    pos = np.arange(n)[:, None]
    i = np.arange(d)[None, :]
    ang = pos / np.power(10000.0, (2 * (i // 2)) / d)
    return np.where(i % 2 == 0, np.sin(ang), np.cos(ang))


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


class Model:
    def __init__(self, vocab, n, d, hidden, seed):
        g = Rng(seed)
        self.n, self.d = n, d
        self.P = sinusoidal(n, d)
        self.p = {"E": normals(g, (vocab, d), 1.0 / math.sqrt(d))}
        for k in PROJ:
            self.p[k] = normals(g, (d, d), 1.0 / math.sqrt(d))
        self.heads = {}
        self.hidden = hidden
        self.g = g
        self.lora = {}
        self.scale = 1.0

    # ---- parameters -------------------------------------------------------------------------------
    def add_head(self, name, n_classes):
        g = self.g
        self.heads[name] = {"W1": normals(g, (self.d, self.hidden), math.sqrt(2.0 / self.d)), "b1": np.zeros(self.hidden),
                            "W2": normals(g, (self.hidden, n_classes), math.sqrt(1.0 / self.hidden)), "b2": np.zeros(n_classes)}

    def add_lora(self, targets, r, alpha, seed):
        g = Rng(seed)
        self.lora = {k: {"A": normals(g, (self.d, r), 1.0 / math.sqrt(self.d)), "B": np.zeros((r, self.d))} for k in targets}
        self.scale = alpha / r

    def eff(self, k):
        W = self.p[k]
        if k in self.lora:
            W = W + self.scale * self.lora[k]["A"] @ self.lora[k]["B"]
        return W

    def merge(self):
        """Fold every adapter into its base matrix and drop the adapters."""
        for k in list(self.lora):
            self.p[k] = self.eff(k)
        self.lora = {}

    def count(self, which):
        if which == "encoder":
            return sum(v.size for v in self.p.values())
        if which == "lora":
            return sum(m["A"].size + m["B"].size for m in self.lora.values())
        return sum(v.size for v in self.heads[which].values())

    # ---- forward and backward -----------------------------------------------------------------------
    def forward(self, T, head):
        c = {"T": T}
        X0 = self.p["E"][T] + self.P
        W = {k: self.eff(k) for k in PROJ}
        Q, K, V = X0 @ W["Wq"], X0 @ W["Wk"], X0 @ W["Wv"]
        A = softmax(Q @ K.transpose(0, 2, 1) / math.sqrt(self.d))
        AV = A @ V
        X1 = X0 + AV @ W["Wo"]
        z = X1.mean(axis=1)
        h = self.heads[head]
        u = z @ h["W1"] + h["b1"]
        a = np.maximum(u, 0)
        logits = a @ h["W2"] + h["b2"]
        c.update(X0=X0, W=W, Q=Q, K=K, V=V, A=A, AV=AV, z=z, u=u, a=a, head=head)
        return logits, c

    def backward(self, dlogits, c):
        """Gradients of a scalar loss whose gradient with respect to the logits is dlogits."""
        h = self.heads[c["head"]]
        gh = {"W2": c["a"].T @ dlogits, "b2": dlogits.sum(0)}
        da = dlogits @ h["W2"].T
        du = da * (c["u"] > 0)
        gh["W1"] = c["z"].T @ du
        gh["b1"] = du.sum(0)
        dz = du @ h["W1"].T
        n = c["X0"].shape[1]
        dX1 = np.repeat(dz[:, None, :] / n, n, axis=1)
        W = c["W"]
        gW = {"Wo": np.einsum("bnd,bne->de", c["AV"], dX1)}
        dAV = dX1 @ W["Wo"].T
        dA = dAV @ c["V"].transpose(0, 2, 1)
        dV = c["A"].transpose(0, 2, 1) @ dAV
        A = c["A"]
        dS = A * (dA - (dA * A).sum(-1, keepdims=True)) / math.sqrt(self.d)
        dQ = dS @ c["K"]
        dK = dS.transpose(0, 2, 1) @ c["Q"]
        X0 = c["X0"]
        gW["Wq"] = np.einsum("bnd,bne->de", X0, dQ)
        gW["Wk"] = np.einsum("bnd,bne->de", X0, dK)
        gW["Wv"] = np.einsum("bnd,bne->de", X0, dV)
        dX0 = dX1 + dQ @ W["Wq"].T + dK @ W["Wk"].T + dV @ W["Wv"].T
        gE = np.zeros_like(self.p["E"])
        np.add.at(gE, c["T"], dX0)
        g = {"E": gE, **gW}
        gl = {}
        for k, m in self.lora.items():   # W_eff = W + s A B  =>  dA = s dW B^T, dB = s A^T dW
            gl[k] = {"A": self.scale * gW[k] @ m["B"].T, "B": self.scale * m["A"].T @ gW[k]}
        return g, gh, gl


def xent(logits, y, soft=None, T=1.0):
    """Mean cross-entropy and its gradient. With soft targets (probabilities), the loss is the cross-entropy
    of softmax(logits / T) against them, multiplied by T^2 as Hinton et al. (2015) recommend."""
    B = len(logits)
    if soft is None:
        p = softmax(logits)
        loss = -np.mean(np.log(p[np.arange(B), y] + 1e-300))
        d = p.copy()
        d[np.arange(B), y] -= 1
        return loss, d / B
    p = softmax(logits / T)
    loss = -T * T * np.mean(np.sum(soft * np.log(p + 1e-300), axis=1))
    return loss, T * (p - soft) / B


class Adam:
    def __init__(self, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.m, self.v, self.t = lr, b1, b2, eps, {}, {}, 0

    def step(self, params, grads):
        """params and grads: matching flat dicts of name -> array; arrays are updated in place."""
        self.t += 1
        for k, gk in grads.items():
            if k not in self.m:
                self.m[k], self.v[k] = np.zeros_like(gk), np.zeros_like(gk)
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * gk
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * gk * gk
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


def train(model, head, X, y, mode, steps, lr, batch, seed, soft=None, T=1.0, penalty=None, replay=None, every=0, probe=None):
    """mode: 'full' (encoder and head), 'head' (head only), 'lora' (adapters and head).
    penalty: function(model) -> dict of extra encoder gradients (used for elastic weight consolidation).
    replay: (X_old, y_old, old_head): after each step, one step on a batch of the old task, old head trained too.
    every, probe: call probe(step) every `every` steps (for learning curves).
    Returns the number of trainable parameters."""
    g = Rng(seed)
    opt = Adam(lr)
    for step in range(steps):
        if every and step % every == 0 and probe:
            probe(step)
        idx = np.array([g.index(len(X)) for _ in range(batch)])
        logits, c = model.forward(X[idx], head)
        _, d = xent(logits, None if soft is not None else y[idx], None if soft is None else soft[idx], T)
        ge, gh, gl = model.backward(d, c)
        params, grads = {}, {}
        for k, v in model.heads[head].items():
            params["h." + k], grads["h." + k] = v, gh[k]
        if mode == "full":
            extra = penalty(model) if penalty else {}
            for k, v in model.p.items():
                params["e." + k], grads["e." + k] = v, ge[k] + extra.get(k, 0.0)
        if mode == "lora":
            for k, m in model.lora.items():
                for kk in ("A", "B"):
                    params[f"l.{k}.{kk}"], grads[f"l.{k}.{kk}"] = m[kk], gl[k][kk]
        opt.step(params, grads)
        if replay is not None:
            Xo, yo, ho = replay
            idx = np.array([g.index(len(Xo)) for _ in range(batch)])
            logits, c = model.forward(Xo[idx], ho)
            _, d = xent(logits, yo[idx])
            ge, gh, _ = model.backward(d, c)
            p2 = {"h." + k: v for k, v in model.heads[ho].items()}
            g2 = {"h." + k: gh[k] for k in model.heads[ho]}
            if mode == "full":
                p2.update({"e." + k: v for k, v in model.p.items()})
                g2.update({"e." + k: ge[k] for k in model.p})
            if not hasattr(opt, "old"):
                opt.old = Adam(lr)
            opt.old.step(p2, g2)
    if every and probe:
        probe(steps)
    return sum(v.size for v in params.values())


def accuracy(model, head, X, y, batch=500):
    pred = np.concatenate([model.forward(X[i:i + batch], head)[0].argmax(1) for i in range(0, len(X), batch)])
    return int((pred == y).sum()), len(y)


def logits_all(model, head, X, batch=500):
    return np.concatenate([model.forward(X[i:i + batch], head)[0] for i in range(0, len(X), batch)])


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h

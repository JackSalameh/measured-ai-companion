"""tfkit: the transformer of chapter 7 (Volume II), written in NumPy so that every step can be read.

Forward pass only; nothing here is trained. Rules kept from the rest of the volume:
  * every random number comes from the series generator Rng (workbench/data/rng.py), never from NumPy;
  * NumPy does the arithmetic, in float64;
  * shapes follow the paper: a sequence is a matrix X with one row per token and d_model columns.

Contents: softmax, scaled dot-product attention (vectorized and as explicit loops), masks, sinusoidal
positions, multi-head attention, layer normalization, the feed-forward block, one transformer block
(post-LN as in Vaswani et al. 2017, or pre-LN), and a tiny decoder-only model used again in chapter 8.
"""
import math
import pathlib
import sys

import numpy as np

DATA = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "workbench" / "data").is_dir()) / "workbench" / "data"
sys.path.insert(0, str(DATA))
from rng import Rng  # noqa: E402,F401


def normals(g, shape, sd=1.0):
    """An array of the given shape filled row by row with N(0, sd^2) draws from Rng g."""
    n = int(np.prod(shape))
    return np.array([g.normal(0.0, sd) for _ in range(n)]).reshape(shape)


def softmax(z, axis=-1):
    """Softmax along an axis; the largest value is subtracted first, which leaves the result unchanged
    and keeps exp() from overflowing. Entries equal to -inf (masked) get weight exactly 0."""
    m = np.max(z, axis=axis, keepdims=True)
    e = np.exp(z - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def causal_mask(n):
    """n x n matrix with 0 on and below the diagonal and -inf above: row i may look at columns 0..i."""
    m = np.zeros((n, n))
    m[np.triu_indices(n, k=1)] = -np.inf
    return m


def attention(Q, K, V, mask=None, scale=True):
    """Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + mask) V  (Vaswani et al. 2017, eq. 1).
    Returns the output (n x d_v) and the weights (n x m)."""
    d_k = K.shape[-1]
    S = Q @ K.T
    if scale:
        S = S / math.sqrt(d_k)
    if mask is not None:
        S = S + mask
    W = softmax(S, axis=-1)
    return W @ V, W


def attention_loop(Q, K, V, mask=None):
    """The same computation with explicit loops and no matrix products: an independent check."""
    n, m, d_k, d_v = Q.shape[0], K.shape[0], K.shape[1], V.shape[1]
    out = np.zeros((n, d_v))
    for i in range(n):
        s = []
        for j in range(m):
            if mask is not None and mask[i, j] == -np.inf:
                continue
            s.append((j, sum(Q[i, c] * K[j, c] for c in range(d_k)) / math.sqrt(d_k)))
        top = max(v for _, v in s)
        e = [(j, math.exp(v - top)) for j, v in s]
        z = sum(v for _, v in e)
        for j, w in e:
            for c in range(d_v):
                out[i, c] += w / z * V[j, c]
    return out


def sinusoidal(n, d):
    """PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(pos / 10000^(2i/d))  (paper, section 3.5)."""
    pe = np.zeros((n, d))
    pos = np.arange(n)[:, None]
    i = np.arange(0, d, 2)[None, :]
    angle = pos / np.power(10000.0, i / d)
    pe[:, 0::2] = np.sin(angle)
    pe[:, 1::2] = np.cos(angle[:, : d // 2])
    return pe


class MultiHead:
    """Multi-head attention: h heads of size d_k = d_model / h, then the output projection W_O.
    Each projection is a d_model x d_model matrix with a bias; head i uses columns i*d_k .. (i+1)*d_k - 1."""

    def __init__(self, d_model, h, g):
        assert d_model % h == 0
        self.d, self.h, self.dk = d_model, h, d_model // h
        sd = 1.0 / math.sqrt(d_model)
        self.p = {k: normals(g, (d_model, d_model), sd) for k in ("Wq", "Wk", "Wv", "Wo")}
        self.p.update({k: normals(g, (d_model,), 0.1) for k in ("bq", "bk", "bv", "bo")})

    def n_params(self):
        return sum(v.size for v in self.p.values())

    def __call__(self, Xq, Xkv=None, mask=None, return_weights=False):
        p = self.p
        Xkv = Xq if Xkv is None else Xkv
        Q, K, V = Xq @ p["Wq"] + p["bq"], Xkv @ p["Wk"] + p["bk"], Xkv @ p["Wv"] + p["bv"]
        heads, weights = [], []
        for i in range(self.h):
            c = slice(i * self.dk, (i + 1) * self.dk)
            o, w = attention(Q[:, c], K[:, c], V[:, c], mask)
            heads.append(o)
            weights.append(w)
        out = np.concatenate(heads, axis=1) @ p["Wo"] + p["bo"]
        return (out, weights) if return_weights else out

    def loop(self, Xq, Xkv=None, mask=None):
        """Independent version: loops over heads and positions, no shared attention code."""
        p = self.p
        Xkv = Xq if Xkv is None else Xkv
        Q, K, V = Xq @ p["Wq"] + p["bq"], Xkv @ p["Wk"] + p["bk"], Xkv @ p["Wv"] + p["bv"]
        cat = np.zeros((Xq.shape[0], self.d))
        for i in range(self.h):
            c = slice(i * self.dk, (i + 1) * self.dk)
            cat[:, c] = attention_loop(Q[:, c], K[:, c], V[:, c], mask)
        return cat @ p["Wo"] + p["bo"]


def layer_norm(X, gain, bias, eps=1e-5):
    """Normalize each row (one token) to mean 0 and variance 1 over its d_model features, then scale and
    shift (Ba et al. 2016). The variance divides by d (population variance), as the libraries do."""
    mu = X.mean(axis=-1, keepdims=True)
    var = ((X - mu) ** 2).mean(axis=-1, keepdims=True)
    return gain * (X - mu) / np.sqrt(var + eps) + bias


class FeedForward:
    """FFN(x) = max(0, x W1 + b1) W2 + b2, applied to each token separately (paper, section 3.3)."""

    def __init__(self, d_model, d_ff, g):
        self.p = {"W1": normals(g, (d_model, d_ff), 1.0 / math.sqrt(d_model)), "b1": normals(g, (d_ff,), 0.1),
                  "W2": normals(g, (d_ff, d_model), 1.0 / math.sqrt(d_ff)), "b2": normals(g, (d_model,), 0.1)}

    def n_params(self):
        return sum(v.size for v in self.p.values())

    def __call__(self, X):
        p = self.p
        return np.maximum(0.0, X @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]


class Block:
    """One transformer block: self-attention and feed-forward, each with a residual connection and a layer
    normalization. post_ln=True follows the paper: LayerNorm(x + Sublayer(x)). post_ln=False is the pre-LN
    form: x + Sublayer(LayerNorm(x))."""

    def __init__(self, d_model, h, d_ff, g, post_ln=True):
        self.att, self.ffn, self.post_ln = MultiHead(d_model, h, g), FeedForward(d_model, d_ff, g), post_ln
        self.ln = {k: np.ones(d_model) if k.startswith("g") else np.zeros(d_model) for k in ("g1", "b1", "g2", "b2")}

    def n_params(self):
        return self.att.n_params() + self.ffn.n_params() + sum(v.size for v in self.ln.values())

    def __call__(self, X, mask=None):
        L = self.ln
        if self.post_ln:
            Y = layer_norm(X + self.att(X, mask=mask), L["g1"], L["b1"])
            return layer_norm(Y + self.ffn(Y), L["g2"], L["b2"])
        Y = X + self.att(layer_norm(X, L["g1"], L["b1"]), mask=mask)
        return Y + self.ffn(layer_norm(Y, L["g2"], L["b2"]))


class TinyLM:
    """A tiny decoder-only language model: token embedding E (vocab x d), sinusoidal positions, n_layers
    pre-LN blocks with a causal mask, a final layer normalization, and output scores X E^T (the embedding
    matrix is shared with the output layer, as in the paper, section 3.4). The weights are random and fixed
    by the seed: the model is untrained and exists to be inspected and, in chapter 8, measured."""

    def __init__(self, vocab=64, d_model=32, h=4, d_ff=128, n_layers=2, seed=701):
        g = Rng(seed)
        self.vocab, self.d = vocab, d_model
        self.E = normals(g, (vocab, d_model), 1.0)
        self.blocks = [Block(d_model, h, d_ff, g, post_ln=False) for _ in range(n_layers)]
        self.gf, self.bf = np.ones(d_model), np.zeros(d_model)

    def n_params(self):
        return self.E.size + sum(b.n_params() for b in self.blocks) + self.gf.size + self.bf.size

    def logits(self, tokens):
        n = len(tokens)
        X = self.E[tokens] + sinusoidal(n, self.d)
        mask = causal_mask(n)
        for b in self.blocks:
            X = b(X, mask)
        return layer_norm(X, self.gf, self.bf) @ self.E.T

    def generate(self, prompt, steps):
        """Greedy decoding without a cache: the whole sequence is recomputed for every new token."""
        toks = list(prompt)
        for _ in range(steps):
            toks.append(int(np.argmax(self.logits(toks)[-1])))
        return toks

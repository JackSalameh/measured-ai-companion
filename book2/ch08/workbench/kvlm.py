"""kvlm: chapter 7's tiny decoder-only model (tfkit.TinyLM, seed 701) with a key-value cache.

Without a cache, generating token t+1 recomputes the keys and values of all t earlier tokens.
With a cache, each block keeps the keys and values it has already computed and adds one row per
new token; the new token's query attends to the stored rows. The scores must be the same either
way (up to rounding), and the cache must hold 2 x layers x tokens x d_model numbers.
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ch07" / "workbench"))
import tfkit as tf  # noqa: E402


class CachedLM:
    """Wraps a tfkit.TinyLM (pre-LN blocks) and generates one token at a time with a cache."""

    def __init__(self, model):
        self.m = model
        self.reset()

    def reset(self):
        self.K = [np.zeros((0, self.m.d)) for _ in self.m.blocks]
        self.V = [np.zeros((0, self.m.d)) for _ in self.m.blocks]
        self.t = 0

    def cache_bytes(self):
        return sum(k.nbytes + v.nbytes for k, v in zip(self.K, self.V))

    def step(self, token):
        """Process one token at position self.t; return its scores over the vocabulary."""
        m = self.m
        x = (m.E[token] + tf.sinusoidal(self.t + 1, m.d)[self.t])[None, :]
        for li, b in enumerate(m.blocks):
            p, L = b.att.p, b.ln
            h = tf.layer_norm(x, L["g1"], L["b1"])
            q, k, v = h @ p["Wq"] + p["bq"], h @ p["Wk"] + p["bk"], h @ p["Wv"] + p["bv"]
            self.K[li] = np.vstack([self.K[li], k])
            self.V[li] = np.vstack([self.V[li], v])
            heads = []
            for i in range(b.att.h):
                c = slice(i * b.att.dk, (i + 1) * b.att.dk)
                heads.append(tf.attention(q[:, c], self.K[li][:, c], self.V[li][:, c])[0])
            x = x + np.concatenate(heads, axis=1) @ p["Wo"] + p["bo"]
            x = x + b.ffn(tf.layer_norm(x, L["g2"], L["b2"]))
        self.t += 1
        return (tf.layer_norm(x, m.gf, m.bf) @ m.E.T)[0]

    def prefill(self, tokens):
        """Process a prompt one token at a time (a real runtime does this in one pass); return the
        scores after the last prompt token."""
        out = None
        for tok in tokens:
            out = self.step(tok)
        return out

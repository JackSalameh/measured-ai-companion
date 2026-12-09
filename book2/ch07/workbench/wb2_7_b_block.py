"""WB2.7-b Tiny block forward pass: one transformer block, by hand and by program, checked independently.

Parts
  A  The hand example of the chapter: the three tokens of WB2.7-a (d_model 4), one head, W_Q = W_K = W_V =
     W_O = I and zero biases, feed-forward FFN(y) = 0.5 max(0, y) (W1 = I, W2 = 0.5 I, d_ff = 4), layer
     normalization with gain 1 and bias 0, in the post-LN order of the paper. Every stage, without and
     with the causal mask.
  B  A block with random weights (seed 7201): 5 tokens, d_model 8, two heads, d_ff 32, random layer-norm
     gains and biases. tfkit's NumPy block is compared with ref_block.py (plain Python lists, no shared
     code), in four variants: post-LN and pre-LN, without and with the causal mask. The inputs and weights
     are written to expected/block7.json for the MATLAB check.
  C  The tiny decoder-only model of tfkit (seed 701): size, a causality check (changing the last token must
     not change the scores at earlier positions), ten greedy steps, how often the current token scores
     highest, and the same count with the blocks removed. The model is untrained, so its tokens mean
     nothing; chapter 8 measures it.
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
import ref_block  # noqa: E402
import tfkit as tf  # noqa: E402

TOKENS = ["parcel", "arrived", "damaged"]
X_HAND = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 0.0]])


def fmt(v):
    return " ".join(f"{x:6.3f}" for x in v)


def hand_block():
    b = tf.Block(4, 1, 4, tf.Rng(0), post_ln=True)
    I = np.eye(4)
    b.att.p = {"Wq": I, "Wk": I, "Wv": I, "Wo": I, "bq": np.zeros(4), "bk": np.zeros(4), "bv": np.zeros(4), "bo": np.zeros(4)}
    b.ffn.p = {"W1": I, "b1": np.zeros(4), "W2": 0.5 * I, "b2": np.zeros(4)}
    return b


def part_a():
    b = hand_block()
    L = b.ln
    print("A  Hand example: d_model 4, one head, identity projections, FFN(y) = 0.5 max(0, y), post-LN")
    for name, mask in (("no mask", None), ("causal mask", tf.causal_mask(3))):
        A = b.att(X_HAND, mask=mask)
        R1 = X_HAND + A
        Y = tf.layer_norm(R1, L["g1"], L["b1"])
        F = b.ffn(Y)
        Z = tf.layer_norm(Y + F, L["g2"], L["b2"])
        assert np.allclose(Z, b(X_HAND, mask))
        print(f"   {name}")
        for i, t in enumerate(TOKENS):
            print(f"     {t:<8} attention {fmt(A[i])}")
            print(f"     {'':<8} x + att   {fmt(R1[i])}")
            print(f"     {'':<8} LayerNorm {fmt(Y[i])}")
            print(f"     {'':<8} FFN       {fmt(F[i])}")
            print(f"     {'':<8} output    {fmt(Z[i])}")


def random_block(post_ln, g_seed=7201):
    g = tf.Rng(g_seed)
    b = tf.Block(8, 2, 32, g, post_ln=post_ln)
    b.ln = {"g1": 1.0 + tf.normals(g, (8,), 0.2), "b1": tf.normals(g, (8,), 0.2),
            "g2": 1.0 + tf.normals(g, (8,), 0.2), "b2": tf.normals(g, (8,), 0.2)}
    X = tf.normals(g, (5, 8))
    return b, X


def as_lists(b):
    w = {k: v.tolist() for k, v in {**b.att.p, **b.ffn.p}.items()}
    w.update({"g1": b.ln["g1"].tolist(), "n1": b.ln["b1"].tolist(), "g2": b.ln["g2"].tolist(), "n2": b.ln["b2"].tolist()})
    return w


def part_b(write=True):
    print("B  Random block (seed 7201): 5 tokens, d_model 8, 2 heads, d_ff 32; NumPy against plain Python")
    export = {}
    for post in (True, False):
        b, X = random_block(post)
        w = as_lists(b)
        for causal in (False, True):
            mask = tf.causal_mask(5) if causal else None
            out = b(X, mask)
            ref = np.array(ref_block.block(X.tolist(), w, 2, causal=causal, post_ln=post))
            name = f"{'post' if post else 'pre'}-LN, {'causal mask' if causal else 'no mask'}"
            print(f"   {name:<24} largest difference {np.max(np.abs(out - ref)):.1e}; first token {fmt(out[0][:4])} ...")
            export[f"{'post' if post else 'pre'}_{'causal' if causal else 'full'}"] = out.tolist()
        if post:
            export.update({"X": X.tolist(), "w": w})
    if write:
        (HERE / "expected" / "block7.json").write_text(json.dumps(export, indent=1), encoding="utf-8")


def part_c():
    m = tf.TinyLM()
    print(f"C  Tiny decoder-only model (tfkit.TinyLM, seed 701): vocab {m.vocab}, d_model {m.d}, "
          f"{len(m.blocks)} blocks, 4 heads, d_ff 128")
    emb = m.E.size
    per_block = m.blocks[0].n_params()
    print(f"   parameters: embedding {emb:,} (shared with the output), {per_block:,} per block, "
          f"final norm {m.gf.size + m.bf.size}; total {m.n_params():,}")
    toks = [5, 17, 42, 8, 33, 21]
    a = m.logits(toks)
    b = m.logits(toks[:-1] + [60])
    print(f"   change the last of {len(toks)} tokens: largest change at earlier positions "
          f"{np.max(np.abs(a[:-1] - b[:-1])):.1e}, at the last position {np.max(np.abs(a[-1] - b[-1])):.2f}")
    print(f"   greedy from {toks[:3]}: {m.generate(toks[:3], 10)[3:]}")
    g = tf.Rng(7202)
    seq = [g.index(m.vocab) for _ in range(50)]
    top = np.argmax(m.logits(seq), axis=1)
    same = int(np.sum(top == np.array(seq)))
    self_dot = np.mean(np.sum(m.E * m.E, axis=1))
    other = np.mean(np.abs(m.E @ m.E.T)[~np.eye(m.vocab, dtype=bool)])
    print(f"   50 random tokens (seed 7202): the highest score is the current token itself at {same} of 50 positions")
    X0 = m.E[seq] + tf.sinusoidal(len(seq), m.d)
    same0 = int(np.sum(np.argmax(tf.layer_norm(X0, m.gf, m.bf) @ m.E.T, axis=1) == np.array(seq)))
    print(f"   blocks removed (embedding + positions, final norm, shared output): current token highest at {same0} of 50")
    print(f"   embedding dot products: with itself {self_dot:.1f} on average, |with another token| {other:.1f}")


def main():
    print("WB2.7-b  Tiny block forward pass (tfkit.py, ref_block.py)")
    part_a()
    part_b()
    part_c()


if __name__ == "__main__":
    main()

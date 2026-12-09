"""WB2.7-a Attention in NumPy: scaled dot-product and multi-head attention, checked against loops.

Parts
  A  The three tokens of Volume I (parcel, arrived, damaged), now as 4-number inputs; with W_Q = W_K = W_V = I
     the scores are X X^T / sqrt(4). Weights and outputs without and with the causal mask.
  B  The vectorized code against explicit loops (tfkit.attention_loop, no matrix products): one head and
     four heads, with and without the mask.
  C  Why divide by sqrt(d_k): queries and keys with independent N(0, 1) components, 16 keys, 500 trials per
     d_k. Spread of the scores, largest weight, and the size of the softmax's Jacobian (how strongly the
     weights respond to the scores, which is what the gradient passes through), unscaled and scaled.
  D  Order: permuting the input rows permutes the output rows of self-attention exactly; after adding
     sinusoidal positions it no longer does, and neither with the causal mask (which itself depends on order).
  E  Parameter count of multi-head attention for the base configuration of Vaswani et al. (d_model 512, h 8).
Random numbers come from the series generator Rng (seeds 7101 to 7104).
"""
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import tfkit as tf  # noqa: E402

TOKENS = ["parcel", "arrived", "damaged"]
X_HAND = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 0.0]])
D_KS = (4, 16, 64, 256, 1024)
TRIALS, N_KEYS = 500, 16
PERM = [2, 0, 4, 1, 3]


def fmt(v, w=6, p=3):
    return " ".join(f"{x:{w}.{p}f}" for x in v)


def part_a():
    print("A  Three tokens, d_model = d_k = 4, W_Q = W_K = W_V = I (so Q = K = V = X)")
    for name, mask in (("no mask", None), ("causal mask", tf.causal_mask(3))):
        out, W = tf.attention(X_HAND, X_HAND, X_HAND, mask)
        print(f"   {name}")
        for i, t in enumerate(TOKENS):
            s = X_HAND[i] @ X_HAND.T / 2.0
            print(f"     {t:<8} scores {fmt(s, 5, 2)}   weights {fmt(W[i])}   output {fmt(out[i])}")


def part_b():
    g = tf.Rng(7101)
    print("B  Vectorized code against explicit loops (largest absolute difference)")
    Q, K, V = (tf.normals(g, (6, 16)) for _ in range(3))
    for name, mask in (("one head, no mask", None), ("one head, causal mask", tf.causal_mask(6))):
        d = np.max(np.abs(tf.attention(Q, K, V, mask)[0] - tf.attention_loop(Q, K, V, mask)))
        print(f"   {name:<28} {d:.1e}")
    mh = tf.MultiHead(16, 4, g)
    X = tf.normals(g, (6, 16))
    for name, mask in (("four heads, no mask", None), ("four heads, causal mask", tf.causal_mask(6))):
        d = np.max(np.abs(mh(X, mask=mask) - mh.loop(X, mask=mask)))
        print(f"   {name:<28} {d:.1e}")
    W = tf.attention(Q, K, V, tf.causal_mask(6))[1]
    print(f"   causal weights above the diagonal: max {np.max(np.triu(W, 1)):.1f}; row sums {fmt(W.sum(1), 4, 3)}")


def jacobian_norm(p):
    """Frobenius norm of d softmax / d scores = diag(p) - p p^T."""
    return float(np.linalg.norm(np.diag(p) - np.outer(p, p)))


def part_c():
    """For each d_k: spread of the scores; mean largest weight; share of saturated rows (largest weight
    above 0.99); median size of the softmax Jacobian d p / d s; median and mean size of d p / d q, the
    derivative of the weights with respect to the query, which includes the factor 1/sqrt(d_k) when scaled.
    Medians are reported beside means because a few unsaturated rows carry large derivatives."""
    g = tf.Rng(7102)
    print(f"C  Scores q.k for N(0,1) components; {N_KEYS} keys, {TRIALS} trials per d_k; u = unscaled, s = scaled")
    print("   d_k   score SD     largest weight   saturated rows   median |dp/ds|   median |dp/dq|   mean |dp/dq|")
    print("          u     s        u      s         u      s         u      s         u      s        u      s")
    rows = []
    for dk in D_KS:
        st = {k: {True: [], False: []} for k in ("sd", "mx", "js", "jq")}
        for _ in range(TRIALS):
            q = tf.normals(g, (dk,))
            K = tf.normals(g, (N_KEYS, dk))
            raw = K @ q
            for scale in (False, True):
                c = math.sqrt(dk) if scale else 1.0
                s = raw / c
                p = tf.softmax(s)
                J = np.diag(p) - np.outer(p, p)
                st["sd"][scale].append(s)
                st["mx"][scale].append(p.max())
                st["js"][scale].append(float(np.linalg.norm(J)))
                st["jq"][scale].append(float(np.linalg.norm(J @ K / c)))
        r = {"dk": dk}
        for scale, tag in ((False, "u"), (True, "s")):
            r[f"sd_{tag}"] = float(np.std(np.concatenate(st["sd"][scale])))
            r[f"mx_{tag}"] = float(np.mean(st["mx"][scale]))
            r[f"sat_{tag}"] = float(np.mean(np.array(st["mx"][scale]) > 0.99))
            r[f"js_{tag}"] = float(np.median(st["js"][scale]))
            r[f"jq_{tag}"] = float(np.median(st["jq"][scale]))
            r[f"jqm_{tag}"] = float(np.mean(st["jq"][scale]))
        rows.append(r)
        print(f"   {dk:>4} {r['sd_u']:6.2f} {r['sd_s']:5.2f}    {r['mx_u']:5.3f} {r['mx_s']:5.3f}     "
              f"{r['sat_u']:5.3f} {r['sat_s']:5.3f}     {r['js_u']:5.3f} {r['js_s']:5.3f}     "
              f"{r['jq_u']:5.3f} {r['jq_s']:5.3f}    {r['jqm_u']:5.3f} {r['jqm_s']:5.3f}")
    print(f"   uniform weights over {N_KEYS} keys: largest weight {1 / N_KEYS:.4f}, |dp/ds| "
          f"{jacobian_norm(np.full(N_KEYS, 1 / N_KEYS)):.3f}; one-hot weights: 1 and 0")
    return rows


def part_d():
    g = tf.Rng(7103)
    mh = tf.MultiHead(8, 2, g)
    X = tf.normals(g, (5, 8))
    P = np.eye(5)[PERM]
    print(f"D  Order: two heads, 5 tokens, d_model 8; rows reordered as {PERM}")
    d0 = np.max(np.abs(mh(P @ X) - P @ mh(X)))
    pe = tf.sinusoidal(5, 8)
    d1 = np.max(np.abs(mh(P @ X + pe) - P @ mh(X + pe)))
    print(f"   without positions: largest |out(PX) - P out(X)| = {d0:.1e}")
    print(f"   with sinusoidal positions added: largest difference = {d1:.3f}")
    m = tf.causal_mask(5)
    d2 = np.max(np.abs(mh(P @ X, mask=m) - P @ mh(X, mask=m)))
    print(f"   no positions, causal mask: largest difference = {d2:.3f}")
    return d0, d1, d2


def part_e():
    d, h = 512, 8
    dk = d // h
    weights, biases = 4 * d * d, 4 * d
    print(f"E  Multi-head attention, d_model {d}, h {h}: each head projects to d_k = d_v = {dk}")
    print(f"   per head: W_Q, W_K, W_V of {d} x {dk}; all heads together: 3 x {d} x {d}; W_O: {d} x {d}")
    print(f"   weights 4 d^2 = {weights:,}; biases 4 d = {biases:,}; total {weights + biases:,}")
    print(f"   one head of size {d} would have the same count: {weights + biases:,}")


def main():
    print("WB2.7-a  Attention in NumPy (tfkit.py)")
    part_a()
    part_b()
    part_c()
    part_d()
    part_e()


if __name__ == "__main__":
    main()

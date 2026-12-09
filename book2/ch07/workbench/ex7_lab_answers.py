"""ex7_lab_answers: answer to the chapter 7 lab (O4).

One pre-LN block with random weights (seed 7301): 8 tokens, d_model 8, two heads, d_ff 32. For each
position j, token j is replaced by a fresh random vector and the program counts the output positions that
change (largest change above 1e-12), without the mask (encoder) and with the causal mask (decoder).
Then cross-attention: 3 decoder positions query 5 encoder positions; shapes, and which decoder outputs
change when one encoder token changes.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import tfkit as tf  # noqa: E402

N, D = 8, 8


def changed(a, b):
    return [i for i in range(a.shape[0]) if np.max(np.abs(a[i] - b[i])) > 1e-12]


def main():
    g = tf.Rng(7301)
    blk = tf.Block(D, 2, 32, g, post_ln=False)
    X = tf.normals(g, (N, D))
    print("ex7_lab_answers  Which outputs change when one input token changes (8 tokens)")
    print("   j   encoder (no mask)   decoder (causal mask)")
    for j in range(N):
        X2 = X.copy()
        X2[j] = tf.normals(g, (D,))
        enc = changed(blk(X), blk(X2))
        dec = changed(blk(X, tf.causal_mask(N)), blk(X2, tf.causal_mask(N)))
        pl = lambda k: f"{k} position" + ("s" if k > 1 else " ")
        print(f"   {j}   {pl(len(enc))}          {pl(len(dec))} ({dec[0]} to {dec[-1]})")
    mh = tf.MultiHead(D, 2, g)
    Xd, Xe = tf.normals(g, (3, D)), tf.normals(g, (5, D))
    out, w = mh(Xd, Xe, return_weights=True)
    Xe2 = Xe.copy()
    Xe2[4] = tf.normals(g, (D,))
    print(f"   cross-attention: output {out.shape[0]} x {out.shape[1]}, weights per head {w[0].shape[0]} x {w[0].shape[1]}")
    print(f"   changing encoder token 4 changes decoder outputs {changed(out, mh(Xd, Xe2))}")


if __name__ == "__main__":
    main()

"""Scores of the chapter 3 and 4 diagnosers on unseen bearings, for chapter 5 (Volume II).

For every one of the 2,595 fault segments: the class probabilities of the chapter 4 network (seed 411,
Adam 0.003, 20 epochs, batch 32) trained without the segment's fault size, exactly as in WB2.4-b; and the
three envelope ratios of chapter 3 (training-free; the rule calls the class with the largest ratio).
Also, for comparison, the probabilities of the same network trained on a random 80% of the segments and
scored on the other 20% (fold 1 of the stratified split, seed 401; bearings shared).
Cached in out/scores5.npz after the first run (about 2 minutes on one CPU core).
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ch04" / "workbench"))
import data4  # noqa: E402
import nn  # noqa: E402
import wb2_4_b_network_vs_baseline as wb4  # noqa: E402
import wb2_3_b_split_audit as wb3  # noqa: E402
import cwru  # noqa: E402

OUT = HERE / "out"


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def logits(net, X, batch=256):
    return np.vstack([net.forward(X[i:i + batch]) for i in range(0, len(X), batch)])


def scores():
    OUT.mkdir(exist_ok=True)
    f = OUT / "scores5.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return {k: z[k] for k in z.files}
    X, y, meta = data4.segments()
    Z = np.empty((len(y), 3))
    for d, tr, te in data4.size_folds(meta):
        net, _ = wb4.fit(X[tr], y[tr], 411)
        Z[te] = logits(net, X[te])
    tr, va = nn.mlkit.stratified_kfold(y, 5, seed=401)[0]
    net, _ = wb4.fit(X[tr], y[tr], 411)
    Zr = logits(net, X[va])
    F, fmeta = cwru.table()
    keep = fmeta[:, 1] != "N"
    env = F[keep][:, wb3.ENV]
    assert (fmeta[keep][:, 0].astype(int) == meta[:, 0].astype(int)).all()
    out = dict(Z=Z, y=y, meta=meta, Zr=Zr, yr=y[va], env=env)
    np.savez(f, **out)
    return out


if __name__ == "__main__":
    s = scores()
    p = softmax(s["Z"]).argmax(1)
    print(f"held-out sizes: balanced accuracy {data4.balanced(s['y'], p):.3f} over {len(p)} segments (pooled folds)")

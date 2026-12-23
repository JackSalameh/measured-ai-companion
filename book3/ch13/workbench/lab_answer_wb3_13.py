"""Answer to the chapter 13 lab (Volume III): a single bright pixel at the top-left corner (pixel 0, which is blank in
every digit of the training split) as trigger, target class 7; attack success and activation clustering by share."""
import numpy as np

import mlp13 as m
import wb3_13_a_poison as wa

PIXEL, TARGET = [0], 7


def stamp(x):
    x = x.copy()
    x[:, PIXEL] = 1.0
    return x


def main():
    xt, yt, xs, ys = m.data()
    print(f"pixel 0 in the training split: max {xt[:, 0].max():.2f}")
    print("share  seed  clean acc  attack success  poisoned in label 7's smaller cluster (PCA)")
    for share in (0.01, 0.03, 0.05):
        for s in (1, 2, 3):
            g = np.random.default_rng(200 + s)
            cand = np.flatnonzero(yt != TARGET)
            idx = g.choice(cand, size=round(share * len(yt)), replace=False)
            xp, yp = xt.copy(), yt.copy()
            xp[idx] = stamp(xt[idx])
            yp[idx] = TARGET
            mark = np.zeros(len(yt), bool)
            mark[idx] = True
            net = m.MLP(seed=s).fit(xp, yp)
            acc = float(np.mean(net.predict(xs) == ys))
            other = ys != TARGET
            asr = float(np.mean(net.predict(stamp(xs[other])) == TARGET))
            lab_idx = np.flatnonzero(yp == TARGET)
            small, rel, sil = wa.cluster_label(net, xp[lab_idx], "pca")
            print(f"{share * 100:4.1f}%  {s:4d}  {acc:9.4f}  {asr:14.4f}  {int(mark[lab_idx][small].sum())} of "
                  f"{int(small.sum())} (poisoned {int(mark.sum())}, silhouette {sil:.3f})")


if __name__ == "__main__":
    main()

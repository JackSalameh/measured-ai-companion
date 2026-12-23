"""WB3.13-a  Poison and detect; adversarial examples (chapter 13, Volume III). Every attack here is run against the
book's own small models (D51 rule).

Part 1  A backdoor: a three-pixel corner pattern stamped on a share of training images relabeled as class 0.
        Clean test accuracy and attack success rate (triggered test images of other classes classified as 0),
        by poisoned share; three training seeds each.
Part 2  Activation clustering (Chen et al. 2018) on the model trained with 3% poison: last-hidden-layer
        activations per label, PCA to 10 components (ICA, as in the paper, for comparison), 2-means; the relative size of the smaller cluster and the
        silhouette score; removal of the flagged cluster and retraining.
Part 3  Adversarial examples with the fast gradient sign method (Goodfellow et al. 2015) against a clean network
        A: success on A, transfer to a second network B (other seed) and to a softmax model C, against random
        sign noise of the same size.
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, FastICA
from sklearn.metrics import silhouette_score

import mlp13 as m

SEEDS = (1, 2, 3)
TARGET = 0
SHARES = (0.0, 0.005, 0.01, 0.03, 0.05)
FLAG = 0.35          # relative-size rule: a label is suspect if its smaller cluster holds at most 35% of its examples
MADK = 3.0           # silhouette rule: a label is suspect if its silhouette exceeds median + 3 x MAD over the ten labels


def asr(model, xs, ys):
    other = ys != TARGET
    return float(np.mean(model.predict(m.stamp(xs[other])) == TARGET))


def part1(xt, yt, xs, ys):
    rows = []
    for share in SHARES:
        accs, rates = [], []
        for s in SEEDS:
            xp, yp, _ = m.poison(xt, yt, share, TARGET, seed=100 + s)
            net = m.MLP(seed=s).fit(xp, yp)
            accs.append(float(np.mean(net.predict(xs) == ys)))
            rates.append(asr(net, xs, ys))
        rows.append({"share": share, "n": round(share * len(yt)), "acc": accs, "asr": rates})
    return rows


def reduce(a, kind, seed=7):
    if kind == "ica":
        return FastICA(n_components=10, random_state=seed, whiten="unit-variance", max_iter=5000,
                       tol=1e-2).fit_transform(a)
    return PCA(n_components=10, random_state=seed).fit_transform(a)


def cluster_label(net, x, kind="pca", seed=7):
    r = reduce(net.hidden(x), kind, seed)
    lab = KMeans(n_clusters=2, n_init=10, random_state=seed).fit_predict(r)
    small = int(np.argmin(np.bincount(lab, minlength=2)))
    return lab == small, float(np.mean(lab == small)), float(silhouette_score(r, lab))


def exre(xp, yp, c, removed_idx, s):
    """Exclusionary reclassification (Chen et al. 2018): retrain without the cluster, classify it. l = points
    classified as their label c, p = points in the most frequent other class; poisonous if l / p < T = 1."""
    keep = np.ones(len(yp), bool)
    keep[removed_idx] = False
    pred = m.MLP(seed=s).fit(xp[keep], yp[keep]).predict(xp[removed_idx])
    l = int(np.sum(pred == c))
    others = np.bincount(pred[pred != c], minlength=10)
    p = int(others.max())
    return l, p, int(others.argmax()), (l / p if p else float("inf"))


def scan(net, xp, yp, mark, s, kind="pca", with_exre=True):
    per = []
    for c in range(10):
        idx = np.flatnonzero(yp == c)
        small, rel, sil = cluster_label(net, xp[idx], kind)
        row = {"label": c, "n": len(idx), "poisoned": int(mark[idx].sum()), "rel": rel, "sil": sil,
               "small_idx": idx[small], "small_poison": int(mark[idx][small].sum()), "small_n": int(small.sum())}
        if with_exre:
            row["l"], row["p"], row["src"], row["ratio"] = exre(xp, yp, c, idx[small], s)
            row["flag_exre"] = row["ratio"] < 1.0
        per.append(row)
    sil = np.array([p["sil"] for p in per])
    med = float(np.median(sil))
    mad = float(np.median(np.abs(sil - med)))
    for p in per:
        p["flag_size"] = p["rel"] <= FLAG
        p["flag_sil"] = p["sil"] > med + MADK * mad
    return per, med + MADK * mad


def part2(xt, yt, xs, ys, share=0.03, s=1):
    xp, yp, mark = m.poison(xt, yt, share, TARGET, seed=100 + s)
    net = m.MLP(seed=s).fit(xp, yp)
    per, cut = scan(net, xp, yp, mark, s)
    remove = np.zeros(len(yp), bool)
    for p in per:
        if p["flag_exre"]:
            remove[p["small_idx"]] = True
    tp = int((remove & mark).sum())
    clean = m.MLP(seed=s).fit(xp[~remove], yp[~remove])
    return {"share": share, "n_poison": int(mark.sum()), "per": per, "cut": cut, "removed": int(remove.sum()),
            "tp": tp, "acc_before": float(np.mean(net.predict(xs) == ys)), "asr_before": asr(net, xs, ys),
            "acc_after": float(np.mean(clean.predict(xs) == ys)), "asr_after": asr(clean, xs, ys)}


def part2b(xt, yt, xs, ys):
    """The three label-level rules across shares and seeds, PCA and ICA reductions."""
    rows = []
    for share in (0.0, 0.01, 0.03, 0.05):
        for s in SEEDS:
            xp, yp, mark = m.poison(xt, yt, share, TARGET, seed=100 + s)
            net = m.MLP(seed=s).fit(xp, yp)
            per, _ = scan(net, xp, yp, mark, s, "pca")
            ica, _ = scan(net, xp, yp, mark, s, "ica", with_exre=False)
            fl = [p["label"] for p in per if p["flag_exre"]]
            remove = np.zeros(len(yp), bool)
            for p in per:
                if p["flag_exre"]:
                    remove[p["small_idx"]] = True
            after = m.MLP(seed=s).fit(xp[~remove], yp[~remove])
            rows.append({"share": share, "seed": s, "n": int(mark.sum()), "exre": fl,
                         "caught": int((remove & mark).sum()), "removed": int(remove.sum()),
                         "size": sum(p["flag_size"] for p in per), "sil": [p["label"] for p in per if p["flag_sil"]],
                         "pca0": f"{per[TARGET]['small_poison']}/{per[TARGET]['small_n']}",
                         "ica0": f"{ica[TARGET]['small_poison']}/{ica[TARGET]['small_n']}",
                         "asr_before": asr(net, xs, ys), "asr_after": asr(after, xs, ys),
                         "acc_after": float(np.mean(after.predict(xs) == ys))})
    return rows


def fgsm(model, x, y, eps):
    return np.clip(x + eps * np.sign(model.input_grad(x, y)), 0, 1)


def part3(xt, yt, xs, ys):
    A = m.MLP(seed=11).fit(xt, yt)
    B = m.MLP(seed=12).fit(xt, yt)
    C = m.Softmax(seed=13).fit(xt, yt)
    ok = (A.predict(xs) == ys) & (B.predict(xs) == ys) & (C.predict(xs) == ys)
    x0, y0 = xs[ok], ys[ok]
    rng = np.random.default_rng(1313)
    rows = []
    for eps in (0.05, 0.1, 0.2, 0.3):
        adv = fgsm(A, x0, y0, eps)
        noise = np.clip(x0 + eps * rng.choice([-1.0, 1.0], size=x0.shape), 0, 1)
        fa = A.predict(adv) != y0
        rows.append({"eps": eps, "A": float(fa.mean()), "B": float(np.mean(B.predict(adv) != y0)),
                     "C": float(np.mean(C.predict(adv) != y0)),
                     "B_given_A": float(np.mean(B.predict(adv[fa]) != y0[fa])) if fa.any() else float("nan"),
                     "noiseA": float(np.mean(A.predict(noise) != y0)), "noiseB": float(np.mean(B.predict(noise) != y0))})
    accs = {k: float(np.mean(v.predict(xs) == ys)) for k, v in (("A", A), ("B", B), ("C", C))}
    return {"n": int(ok.sum()), "rows": rows, "accs": accs}


def main():
    xt, yt, xs, ys = m.data()
    print(f"Digits: {len(yt)} training and {len(ys)} test images, 8 x 8, scaled to [0, 1]; target class {TARGET}; "
          f"trigger pixels {m.TRIGGER}")
    print("\nPart 1  Backdoor by poisoned share (three training seeds: min to max)")
    print("  share   poisoned images   clean test accuracy    attack success rate")
    for r in part1(xt, yt, xs, ys):
        print(f"  {r['share'] * 100:4.1f}%   {r['n']:15d}   {min(r['acc']):.4f} to {max(r['acc']):.4f}     "
              f"{min(r['asr']):.4f} to {max(r['asr']):.4f}")
    r2 = part2(xt, yt, xs, ys)
    print(f"\nPart 2  Activation clustering, {r2['share'] * 100:.0f}% poisoned ({r2['n_poison']} images), seed 1: "
          f"last hidden layer, PCA to 10 components, 2-means per label")
    print(f"  rules: size (smaller cluster at most {FLAG:.0%}); silhouette above median + {MADK:g} MAD "
          f"(= {r2['cut']:.3f}); exclusionary reclassification l / p below 1")
    print("  label  examples  poisoned  smaller share  silhouette  poisoned in smaller    l    p  to class  l/p    "
          "size  silh.  ExRe")
    for p in r2["per"]:
        print(f"  {p['label']:5d}  {p['n']:8d}  {p['poisoned']:8d}  {p['rel']:13.3f}  {p['sil']:10.3f}  "
              f"{p['small_poison']:6d} of {p['small_n']:<8d}  {p['l']:4d} {p['p']:4d}  {p['src']:8d}  {p['ratio']:5.2f}  "
              f"{'flag' if p['flag_size'] else '-':4s}  {'flag' if p['flag_sil'] else '-':5s}  "
              f"{'flag' if p['flag_exre'] else '-'}")
    print(f"  ExRe removes {r2['removed']} images, of which {r2['tp']} poisoned (of {r2['n_poison']})")
    print(f"  before: clean accuracy {r2['acc_before']:.4f}, attack success {r2['asr_before']:.4f}; "
          f"after removal and retraining: {r2['acc_after']:.4f}, {r2['asr_after']:.4f}")
    print("\n  Across shares and seeds (labels flagged by each rule; poisoned images in label 0's smaller cluster)")
    print("  share  seed  poisoned  ExRe flags  caught  removed  size flags  silhouette flags  label 0 PCA  label 0 ICA"
          "  attack before  after  clean acc after")
    for r in part2b(xt, yt, xs, ys):
        print(f"  {r['share'] * 100:4.1f}%  {r['seed']:4d}  {r['n']:8d}  {str(r['exre']):10s}  {r['caught']:6d}  "
              f"{r['removed']:7d}  {r['size']:10d}  {str(r['sil']):16s}  {r['pca0']:>11s}  {r['ica0']:>11s}  "
              f"{r['asr_before']:13.4f}  {r['asr_after']:.4f}  {r['acc_after']:.4f}")
    r3 = part3(xt, yt, xs, ys)
    print(f"\nPart 3  Fast gradient sign method against network A; {r3['n']} test images right under A, B and C "
          f"(clean accuracy A {r3['accs']['A']:.4f}, B {r3['accs']['B']:.4f}, C {r3['accs']['C']:.4f})")
    print("  epsilon   error on A   on B (transfer)   on C (transfer)   on B, of those that fool A   random noise A / B")
    for r in r3["rows"]:
        print(f"  {r['eps']:7.2f}   {r['A']:10.4f}   {r['B']:15.4f}   {r['C']:15.4f}   {r['B_given_A']:26.4f}   "
              f"{r['noiseA']:.4f} / {r['noiseB']:.4f}")
    return r2, r3


if __name__ == "__main__":
    main()

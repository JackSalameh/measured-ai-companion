"""Chapter 1 answers to the lab (b) and the stretch, computed.

Lab (b): logistic regression on random folds, K = 5 and K = 10, each with 20 seeds: the average fold-to-fold SD
and the SD of the 20 cross-validated means.
Stretch: on each stratified training part, the lowest threshold whose training precision reaches 0.4;
recall and precision on the test folds.
Run:  python ex1_lab_answers.py
"""
import numpy as np

import escalations as es
import mlkit as mk
import wb2_1_b_split_chooser as b


def lab(X, y, k, reps=20):
    sds, means = [], []
    for r in range(reps):
        f = [g["bal"] for g in mk.cross_validate(b.MODELS["logistic"], X, y, mk.kfold(len(y), k, b.SEED + 1000 + r))]
        m, s = mk.mean_sd(f)
        means.append(m)
        sds.append(s)
    return float(np.mean(sds)), float(np.std(means, ddof=1))


def stretch(X, y):
    rec, prec = [], []
    for tr, te in mk.stratified_kfold(y, 5, b.SEED):
        m = b.MODELS["logistic"]().fit(X[tr], y[tr])
        ptr, pte = m.predict_proba(X[tr]), m.predict_proba(X[te])
        t = next(t for t in sorted(set(ptr.tolist())) if ((ptr >= t) & (y[tr] == 1)).sum() / max(1, (ptr >= t).sum()) >= 0.4)
        s = mk.scores(y[te], (pte >= t).astype(int))
        rec.append(s["rec"])
        prec.append(s["prec"])
    return float(np.mean(rec)), float(np.mean(prec))


def main():
    X, y, *_ = es.load()
    print("Lab (b): logistic regression, random folds, 20 seeds each")
    for k in (5, 10):
        sd, sdm = lab(X, y, k)
        print(f"  K = {k:>2}: average fold-to-fold SD {sd:.3f}; SD of the 20 cross-validated means {sdm:.3f}")
    r, p = stretch(X, y)
    print("Stretch: threshold with training precision at least 0.4, stratified folds")
    print(f"  test recall {r:.3f}, test precision {p:.3f}")


if __name__ == "__main__":
    main()

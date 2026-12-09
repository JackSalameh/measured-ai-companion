"""WB2.1-a  Leakage lab

Three leaks, each measured against the correct pipeline on the same folds:
  A. Scaling fitted on all rows before cross-validation (pre-processing on training and test together).
  B. Feature selection on all rows before cross-validation, on pure noise (after Hastie, Tibshirani and
     Friedman, section 7.10.2): the label is a coin toss, so any score above 0.5 is leaked.
  C. An illegitimate feature: handle_minutes is known only after the ticket is closed.
Run:  python wb2_1_a_leakage_lab.py
"""
import numpy as np

import escalations as es
import mlkit as mk

SEED = 2101
K = 5


def part_a():
    X, y, *_ = es.load()
    splits = mk.stratified_kfold(y, K, SEED)
    right = mk.cross_validate(lambda: mk.Pipeline(mk.Scaler(), mk.Logistic()), X, y, splits)
    Xs = mk.Scaler().fit(X).transform(X)                       # the leak: statistics from every row
    wrong = mk.cross_validate(lambda: mk.Logistic(), Xs, y, splits)
    changed = 0
    for tr, te in splits:                                       # predictions that differ between the two
        a = mk.Pipeline(mk.Scaler(), mk.Logistic()).fit(X[tr], y[tr]).predict_proba(X[te]) >= y[tr].mean()
        b = mk.Logistic().fit(Xs[tr], y[tr]).predict_proba(Xs[te]) >= y[tr].mean()
        changed += int((a != b).sum())
    return right, wrong, changed


def noise_data(seed, n=100, p=2000):
    g = mk.Rng(seed)
    X = np.array([[g.normal() for _ in range(p)] for _ in range(n)])
    y = np.array([1] * (n // 2) + [0] * (n - n // 2))
    y = np.array(mk.shuffled(y.tolist(), g))
    return X, y


def part_b(reps=10, keep=20):
    wrong_means, right_means = [], []
    for r in range(reps):
        X, y = noise_data(SEED + 100 + r)
        splits = mk.stratified_kfold(y, K, SEED + r)
        cols = mk.SelectKBest(keep).fit(X, y).keep             # the leak: chosen with every label
        wrong = mk.cross_validate(lambda: mk.Pipeline(mk.Scaler(), mk.Logistic()), X[:, cols], y, splits, threshold=0.5)
        right = mk.cross_validate(lambda: mk.Pipeline(mk.SelectKBest(keep), mk.Scaler(), mk.Logistic()), X, y, splits,
                                  threshold=0.5)
        wrong_means.append(mk.mean_sd([f["acc"] for f in wrong])[0])
        right_means.append(mk.mean_sd([f["acc"] for f in right])[0])
    return wrong_means, right_means


def part_c():
    X, y, *_ = es.load()
    Xh, *_ = es.load(with_handle=True)
    splits = mk.stratified_kfold(y, K, SEED)
    model = lambda: mk.Pipeline(mk.Scaler(), mk.Logistic())   # noqa: E731
    return mk.cross_validate(model, X, y, splits), mk.cross_validate(model, Xh, y, splits)


def main():
    print(f"WB2.1-a Leakage lab ({K}-fold stratified cross-validation; scores: mean ± SD across folds)")
    right, wrong, changed = part_a()
    print("A. Scaling, logistic regression on the escalation tickets (balanced accuracy)")
    print(f"   scaler fitted inside each training part   {mk.summary(right, 'bal')}")
    print(f"   scaler fitted on all rows first           {mk.summary(wrong, 'bal')}")
    print(f"   test predictions that differ              {changed} of {len(es.load()[1])}")
    wrong_m, right_m = part_b()
    print("B. Selecting 20 of 2,000 noise columns, 100 rows, label a coin toss (accuracy, 10 datasets)")
    print(f"   selection on all rows, then CV            mean {np.mean(wrong_m):.3f}, range {min(wrong_m):.3f} to {max(wrong_m):.3f}")
    print(f"   selection inside each training part       mean {np.mean(right_m):.3f}, range {min(right_m):.3f} to {max(right_m):.3f}")
    legit, leak = part_c()
    print("C. A column known only after the outcome (balanced accuracy)")
    print(f"   features known at ticket time             {mk.summary(legit, 'bal')}")
    print(f"   plus handle_minutes                       {mk.summary(leak, 'bal')}")


if __name__ == "__main__":
    main()

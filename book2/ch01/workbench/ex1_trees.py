"""Chapter 1 example: trees, forests, boosting and an honest hyperparameter search (escalation tickets).

1. One tree, depth 1 to 10: balanced accuracy on its own training rows and by 5-fold cross-validation.
2. A random forest, scored with its first 1, 5, 10, 25 and 50 trees.
3. Gradient boosting (depth 3, learning rate 0.1), scored after 10, 25, 50, 100 and 200 rounds.
5. (printed last) All candidates on the same folds: never flag, logistic regression, the depth-4 tree,
   the 50-tree forest and 100 rounds of boosting.
4. Choosing the tree's depth and minimum leaf size among 30 settings: the best cross-validated score
   (optimistic, because it was the maximum of 30 noisy estimates) against nested cross-validation,
   where the choice is made again inside each outer training part.
All scores: balanced accuracy, threshold = training share of escalations; stratified 5-fold, seed below.
Run:  python ex1_trees.py
"""
import numpy as np

import escalations as es
import mlkit as mk

SEED = 2104
K = 5


def bal_at(models_and_folds, X, y, score):
    vals = [mk.scores(y[te], (score(m, X[te]) >= y[tr].mean()).astype(int))["bal"] for m, (tr, te) in models_and_folds]
    return mk.mean_sd(vals)


def depth_sweep(X, y, splits):
    out = []
    for d in range(1, 11):
        cv = mk.cross_validate(lambda: mk.Tree(d, 1), X, y, splits)
        train = []
        for tr, te in splits:
            t = mk.Tree(d, 1).fit(X[tr], y[tr])
            train.append(mk.scores(y[tr], (t.predict_proba(X[tr]) >= y[tr].mean()).astype(int))["bal"])
        out.append((d, float(np.mean(train)), *mk.mean_sd([f["bal"] for f in cv])))
    return out


def forest_curve(X, y, splits, sizes=(1, 5, 10, 25, 50)):
    fitted = [(mk.Forest(50, 12, 1, seed=SEED).fit(X[tr], y[tr]), (tr, te)) for tr, te in splits]
    return [(n, *bal_at(fitted, X, y, lambda m, Z, n=n: m.predict_proba(Z, n))) for n in sizes]


def boosting_curve(X, y, splits, rounds=(10, 25, 50, 100, 200)):
    fitted = [(mk.Boosting(200, 0.1, 3, 10).fit(X[tr], y[tr]), (tr, te)) for tr, te in splits]
    return [(r, *bal_at(fitted, X, y, lambda m, Z, r=r: m.predict_proba(Z, r))) for r in rounds]


GRID = [(d, leaf) for d in range(1, 11) for leaf in (1, 5, 20)]


def search(X, y, seed):
    """Every setting in GRID scored by stratified 4-fold CV on (X, y); returns the best and its score."""
    splits = mk.stratified_kfold(y, 4, seed)
    res = [(mk.mean_sd([f["bal"] for f in mk.cross_validate(lambda d=d, l=l: mk.Tree(d, l), X, y, splits)])[0], d, l)
           for d, l in GRID]
    best = max(res, key=lambda r: (r[0], -r[1], -r[2]))     # ties: shallower, then smaller leaf
    return best, res


def nested(X, y, outer):
    picks, scores = [], []
    for k, (tr, te) in enumerate(outer):
        (_, d, l), _ = search(X[tr], y[tr], SEED + 10 + k)
        m = mk.Tree(d, l).fit(X[tr], y[tr])
        scores.append(mk.scores(y[te], (m.predict_proba(X[te]) >= y[tr].mean()).astype(int))["bal"])
        picks.append((d, l))
    return picks, scores


def main():
    X, y, *_ = es.load()
    splits = mk.stratified_kfold(y, K, SEED)
    print(f"Trees on the escalation tickets ({len(y)} rows; balanced accuracy; mean ± SD over {K} folds)")
    print("1. One tree: depth, training score, cross-validated score")
    for d, tr, m, s in depth_sweep(X, y, splits):
        print(f"   depth {d:>2}   train {tr:.3f}   CV {m:.3f} ± {s:.3f}")
    print("2. Random forest (depth up to 12, sqrt of the columns tried per node)")
    fc = forest_curve(X, y, splits)
    for n, m, s in fc:
        print(f"   {n:>3} trees   CV {m:.3f} ± {s:.3f}")
    print("3. Gradient boosting (depth 3, learning rate 0.1)")
    bc = boosting_curve(X, y, splits)
    for r, m, s in bc:
        print(f"   {r:>3} rounds   CV {m:.3f} ± {s:.3f}")
    (best, d, l), _ = search(X, y, SEED)
    picks, sc = nested(X, y, splits)
    print(f"4. Search over {len(GRID)} tree settings")
    print(f"   best 4-fold CV score on all rows      {best:.3f} (depth {d}, min leaf {l})")
    print(f"   nested CV estimate                     {np.mean(sc):.3f} ± {np.std(sc, ddof=1):.3f}")
    print("   settings chosen in the outer folds     " + ", ".join(f"({a}, {b})" for a, b in picks))
    print("5. The candidates on the same five folds")
    rows = [("never flag", mk.cross_validate(lambda: mk.Majority(), X, y, splits)),
            ("logistic regression", mk.cross_validate(lambda: mk.Pipeline(mk.Scaler(), mk.Logistic()), X, y, splits)),
            ("tree, depth 4", mk.cross_validate(lambda: mk.Tree(4, 1), X, y, splits))]
    for name, f in rows:
        print(f"   {name:<22} {mk.summary(f, 'bal')}")
    print(f"   {'forest, 50 trees':<22} {fc[-1][1]:.3f} ± {fc[-1][2]:.3f}")
    print(f"   {'boosting, 100 rounds':<22} {bc[3][1]:.3f} ± {bc[3][2]:.3f}")


if __name__ == "__main__":
    main()

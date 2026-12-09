"""WB2.3-b Split audit: the same model and features, scored under three splits of the CWRU fault records.

Task: say where the fault is (inner race, ball, outer race) from one segment of 2,048 samples (0.17 s).
Model: one random forest per class (one against the rest; mlkit.Forest, 30 trees, depth 8, seeds 31-33),
the class with the largest forest output wins.
Splits:
  random   - segments dealt into 5 folds regardless of record (stratified by class, seed 301);
  by load  - one motor load held out at a time: the test bearings were seen at other loads;
  by size  - one fault diameter held out at a time: every test bearing is a bearing never seen in training.
Scores: balanced accuracy over segments, and the share of test records whose segments vote for the right
class, with a Wilson 95% interval over records (segments of one record are not independent).
A training-free rule (the largest of the three envelope ratios), a logistic regression and a constant
prediction are scored on the same held-out sizes. Bearings: the 11 faulty units (location and diameter).
"""
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import cwru  # noqa: E402

mlkit = cwru.mlkit
CLASSES = ["IR", "B", "OR"]
NAMES = {"IR": "inner", "B": "ball", "OR": "outer"}
ENV = [cwru.FEATURES.index(k) for k in ("env_IR", "env_B", "env_OR")]   # in CLASSES order


def wilson(k, n, z=1.959964):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def balanced(y, p):
    return float(np.mean([np.mean(p[y == c] == c) for c in np.unique(y)]))


def fit_predict(Xtr, ytr, Xte, cols=None):
    cols = list(range(Xtr.shape[1])) if cols is None else cols
    out = [mlkit.Forest(n_trees=30, max_depth=8, min_leaf=3, seed=31 + c).fit(Xtr[:, cols], (ytr == c).astype(int)).predict_proba(Xte[:, cols])
           for c in range(3)]
    return np.argmax(np.array(out), axis=0)


def unit_votes(files, units, y, p):
    """Bearings (units) whose records' majority votes are mostly right: a unit counts as right when more
    than half of its records are voted right (a tie counts as wrong). Returns (right, total)."""
    rec = {}
    for f in sorted(set(files.tolist())):
        s = files == f
        rec[f] = int(np.argmax(np.bincount(p[s], minlength=3)) == y[s][0])
    ok = tot = 0
    for u in sorted(set(units.tolist())):
        fs = sorted(set(files[units == u].tolist()))
        ok += int(sum(rec[f] for f in fs) * 2 > len(fs))
        tot += 1
    return ok, tot


def fit_predict_logistic(Xtr, ytr, Xte):
    """One logistic regression per class (chapter 1's Newton solver) on standardized features."""
    out = []
    for c in range(3):
        m = mlkit.Pipeline(mlkit.Scaler(), mlkit.Logistic(l2=1.0)).fit(Xtr, (ytr == c).astype(int))
        out.append(m.predict_proba(Xte))
    return np.argmax(np.array(out), axis=0)


def record_votes(files, y, p):
    """Records whose segment majority is the true class: (correct, total)."""
    ok = 0
    names = sorted(set(files.tolist()))
    for f in names:
        s = files == f
        votes = np.bincount(p[s], minlength=3)
        ok += int(np.argmax(votes) == y[s][0])
    return ok, len(names)


def data():
    X, meta = cwru.table()
    keep = meta[:, 1] != "N"
    return X, meta, keep


def main():
    X, meta, keep = data()
    print("Section 1. Data")
    for loc, name in (("N", "normal"), ("IR", "inner race"), ("B", "ball"), ("OR", "outer race @6")):
        s = meta[:, 1] == loc
        print(f"  {name:14s} {len(set(meta[s, 0].tolist())):2d} records, {int(s.sum()):4d} segments, "
              f"diameters {sorted(set(int(d) for d in meta[s, 2]))}")
    Xf, mf = X[keep], meta[keep]
    y = np.array([CLASSES.index(c) for c in mf[:, 1]])
    files, dia, load = mf[:, 0].astype(int), mf[:, 2].astype(int), mf[:, 3].astype(int)
    units = np.array([f"{c}{d}" for c, d in zip(mf[:, 1], dia)])
    splits = {
        "random": mlkit.stratified_kfold(y, 5, seed=301),
        "by load": [(np.flatnonzero(load != l), np.flatnonzero(load == l)) for l in range(4)],
        "by size": [(np.flatnonzero(dia != d), np.flatnonzero(dia == d)) for d in (7, 14, 21, 28)],
    }
    labels = {"random": [f"fold {i + 1}" for i in range(5)], "by load": [f"{l} hp" for l in range(4)],
              "by size": [f"{d} mils" for d in (7, 14, 21, 28)]}
    print("\nSection 2. Forest on all 13 features; balanced accuracy per test fold")
    print("  (a constant prediction scores 1/3 when a fold has three classes; the 28-mil fold has only inner race and ball, so 1/2)")
    summary = {}
    for name, folds in splits.items():
        accs, ok, tot, uok, utot = [], 0, 0, 0, 0
        for tr, te in folds:
            p = fit_predict(Xf[tr], y[tr], Xf[te])
            accs.append(balanced(y[te], p))
            if name != "random":
                k, n = record_votes(files[te], y[te], p)
                ok, tot = ok + k, tot + n
            if name == "by size":
                k, n = unit_votes(files[te], units[te], y[te], p)
                uok, utot = uok + k, utot + n
        cells = "  ".join(f"{lab} {a:.3f}" for lab, a in zip(labels[name], accs))
        print(f"  {name:8s} {cells}   mean {np.mean(accs):.3f}")
        if name != "random":
            lo, hi = wilson(ok, tot)
            print(f"  {'':8s} records voted right: {ok} of {tot} ({ok / tot:.3f}; Wilson 95% {lo:.3f} to {hi:.3f})")
        if name == "by size":
            lo, hi = wilson(uok, utot)
            print(f"  {'':8s} bearings right (more than half of their records): {uok} of {utot} ({uok / utot:.3f}; Wilson 95% {lo:.3f} to {hi:.3f})")
        summary[name] = (accs, ok, tot)
    print("\nSection 3. Held-out fault size: five methods")
    print(f"  {'method':34s} " + " ".join(f"{d:>8s}" for d in labels["by size"]) + "   records right")
    rule = np.argmax(Xf[:, ENV], axis=1)
    rows = [("constant: most common training class", None, "const"), ("forest, all 13 features", None, "forest"),
            ("logistic, all 13 features", None, "logistic"), ("forest, 3 envelope ratios only", ENV, "forest"),
            ("rule: largest envelope ratio", None, "rule")]
    for label, cols, kind in rows:
        accs, ok, tot = [], 0, 0
        for tr, te in splits["by size"]:
            if kind == "rule":
                p = rule[te]
            elif kind == "const":
                p = np.full(len(te), int(np.argmax(np.bincount(y[tr], minlength=3))))
            elif kind == "logistic":
                p = fit_predict_logistic(Xf[tr], y[tr], Xf[te])
            else:
                p = fit_predict(Xf[tr], y[tr], Xf[te], cols)
            accs.append(balanced(y[te], p))
            k, n = record_votes(files[te], y[te], p)
            ok, tot = ok + k, tot + n
        lo, hi = wilson(ok, tot)
        print(f"  {label:34s} " + " ".join(f"{a:8.3f}" for a in accs) + f"   {ok} of {tot} ({lo:.3f} to {hi:.3f})")
    print("\n  rule, share of segments right per class and held-out size:")
    for c, loc in enumerate(CLASSES):
        cells = []
        for d in (7, 14, 21, 28):
            s = (dia == d) & (y == c)
            cells.append(f"{np.mean(rule[s] == c):8.2f}" if s.any() else f"{'-':>8s}")
        print(f"  {NAMES[loc]:34s} " + " ".join(cells))
    print("\nSection 4. Two condition indicators, median over segments")
    for loc, name in (("N", "normal"), ("IR", "inner race"), ("B", "ball"), ("OR", "outer race")):
        s = meta[:, 1] == loc
        print(f"  {name:12s} RMS {np.median(X[s, 0]):.3f}   kurtosis {np.median(X[s, 1]):.2f}")
    return summary


if __name__ == "__main__":
    main()

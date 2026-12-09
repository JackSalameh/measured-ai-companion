"""mlkit: the small machine-learning toolkit of Volume II, written in NumPy so that every step can be read.

Rules kept throughout the volume:
  * every random choice comes from the series generator Rng (workbench/data/rng.py), never from NumPy,
    so that splits, bootstrap samples and feature draws are the same on every computer;
  * NumPy does the arithmetic only;
  * every step that learns from data has fit() and transform() or predict(), and a Pipeline fits
    them on the training part only.

Contents: data location, splitters (k-fold, stratified, grouped, time-ordered), preprocessing
(imputer, scaler, one-hot encoder, column selector), models (majority baseline, logistic regression,
decision tree, random forest, gradient boosting), Pipeline, cross_validate, metrics.
"""
import math
import pathlib
import sys

import numpy as np

DATA = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "workbench" / "data").is_dir()) / "workbench" / "data"
sys.path.insert(0, str(DATA))
from rng import Rng  # noqa: E402,F401  (re-exported for the chapter programs)


def shuffled(items, g):
    """Fisher-Yates shuffle with the portable generator (same as Volume I, chapter 3)."""
    items = list(items)
    for i in range(len(items) - 1, 0, -1):
        j = g.index(i + 1)
        items[i], items[j] = items[j], items[i]
    return items


# ---------------------------------------------------------------- splitters
# Each splitter returns a list of (train_index, test_index) pairs of NumPy integer arrays.

def kfold(n, k, seed):
    order = shuffled(range(n), Rng(seed))
    folds = [sorted(order[i::k]) for i in range(k)]
    return [(np.array(sorted(set(range(n)) - set(f))), np.array(f)) for f in folds]


def stratified_kfold(y, k, seed):
    """Each class is shuffled and dealt round the folds, so every fold has nearly the class mix of the whole."""
    g = Rng(seed)
    folds = [[] for _ in range(k)]
    start = 0
    for c in sorted(set(y.tolist())):
        idx = shuffled([i for i in range(len(y)) if y[i] == c], g)
        for j, i in enumerate(idx):
            folds[(start + j) % k].append(i)
        start = (start + len(idx)) % k           # the next class continues where this one stopped
    n = len(y)
    return [(np.array(sorted(set(range(n)) - set(f))), np.array(sorted(f))) for f in folds]


def group_kfold(groups, k, seed):
    """All rows of a group go to the same fold. Groups are shuffled, then each is given to the fold
    that currently holds the fewest rows (largest groups first), so fold sizes stay close."""
    g = Rng(seed)
    names = shuffled(sorted(set(groups.tolist())), g)
    size = {name: int((groups == name).sum()) for name in names}
    names.sort(key=lambda name: -size[name])     # stable sort: ties keep the shuffled order
    load, members = [0] * k, [[] for _ in range(k)]
    for name in names:
        f = min(range(k), key=lambda j: (load[j], j))
        members[f].append(name)
        load[f] += size[name]
    out = []
    for f in range(k):
        test = np.flatnonzero(np.isin(groups, members[f]))
        out.append((np.flatnonzero(~np.isin(groups, members[f])), test))
    return out


def time_splits(times, k):
    """Expanding window: sort by time, cut into k+1 equal blocks; fold j trains on blocks 0..j and tests on
    block j+1. No training row is later than a test row (rows with equal times keep their file order)."""
    order = np.argsort(times, kind="stable")
    blocks = np.array_split(order, k + 1)
    return [(np.sort(np.concatenate(blocks[:j + 1])), np.sort(blocks[j + 1])) for j in range(k)]


# ---------------------------------------------------------------- preprocessing

class Imputer:
    """Replaces NaN in each column by that column's median, learned on the data given to fit()."""
    def fit(self, X, y=None):
        self.med = np.array([np.median(c[~np.isnan(c)]) for c in X.T])
        return self

    def transform(self, X):
        X = X.copy()
        r, c = np.nonzero(np.isnan(X))
        X[r, c] = self.med[c]
        return X


class Scaler:
    """Standardizes each column with the mean and standard deviation learned in fit()."""
    def fit(self, X, y=None):
        self.mu = X.mean(axis=0)
        sd = X.std(axis=0)
        self.sd = np.where(sd > 0, sd, 1.0)
        return self

    def transform(self, X):
        return (X - self.mu) / self.sd


class SelectKBest:
    """Keeps the k columns whose absolute correlation with the label is largest (learned in fit)."""
    def __init__(self, k):
        self.k = k

    def fit(self, X, y):
        Xc = X - X.mean(axis=0)
        yc = y - y.mean()
        den = np.sqrt((Xc ** 2).sum(axis=0) * (yc ** 2).sum())
        r = np.abs(Xc.T @ yc) / np.where(den > 0, den, 1.0)
        self.keep = np.sort(np.argsort(-r, kind="stable")[:self.k])
        return self

    def transform(self, X):
        return X[:, self.keep]


class Pipeline:
    """A list of steps; all but the last transform, the last predicts. fit() fits each step on the
    training rows it is given, in order, and passes the transformed rows on."""
    def __init__(self, *steps):
        self.steps = steps

    def fit(self, X, y):
        for s in self.steps[:-1]:
            X = s.fit(X, y).transform(X)
        self.steps[-1].fit(X, y)
        return self

    def _through(self, X):
        for s in self.steps[:-1]:
            X = s.transform(X)
        return X

    def predict(self, X):
        return self.steps[-1].predict(self._through(X))

    def predict_proba(self, X):
        return self.steps[-1].predict_proba(self._through(X))


# ---------------------------------------------------------------- models (binary labels 0/1)

class Majority:
    def fit(self, X, y):
        self.p = float(y.mean())
        return self

    def predict_proba(self, X):
        return np.full(len(X), self.p)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


class Logistic:
    """Logistic regression fitted by Newton's method on the log loss with a small L2 penalty (not on the intercept)."""
    def __init__(self, l2=1.0, iters=25):
        self.l2, self.iters = l2, iters

    def fit(self, X, y):
        A = np.hstack([np.ones((len(X), 1)), X])
        w = np.zeros(A.shape[1])
        P = self.l2 * np.eye(A.shape[1])
        P[0, 0] = 0.0
        for _ in range(self.iters):
            p = 1.0 / (1.0 + np.exp(-(A @ w)))
            grad = A.T @ (p - y) + P @ w
            H = (A * (p * (1 - p))[:, None]).T @ A + P
            step = np.linalg.solve(H, grad)
            w -= step
            if np.max(np.abs(step)) < 1e-10:
                break
        self.w = w
        return self

    def predict_proba(self, X):
        return 1.0 / (1.0 + np.exp(-(self.w[0] + X @ self.w[1:])))

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


def _best_split(x, target, weight, kind, min_leaf):
    """Best threshold on one column. kind 'gini' (target 0/1) or 'sse' (numeric target).
    Returns (gain, threshold) or None. Thresholds are midpoints between distinct sorted values."""
    order = np.argsort(x, kind="stable")
    xs, t = x[order], target[order]
    n = len(xs)
    cnt = np.arange(1, n)                     # rows on the left after each position
    cs = np.cumsum(t)[:-1]
    tot = t.sum()
    if kind == "gini":
        pl, pr = cs / cnt, (tot - cs) / (n - cnt)
        impurity = cnt * 2 * pl * (1 - pl) + (n - cnt) * 2 * pr * (1 - pr)
        parent = n * 2 * (tot / n) * (1 - tot / n)
    else:
        cs2 = np.cumsum(t * t)[:-1]
        tot2 = (t * t).sum()
        impurity = (cs2 - cs * cs / cnt) + ((tot2 - cs2) - (tot - cs) ** 2 / (n - cnt))
        parent = tot2 - tot * tot / n
    ok = (xs[1:] > xs[:-1]) & (cnt >= min_leaf) & (n - cnt >= min_leaf)
    if not ok.any():
        return None
    impurity = np.where(ok, impurity, np.inf)
    i = int(np.argmin(impurity))
    return parent - impurity[i], (xs[i] + xs[i + 1]) / 2


class Tree:
    """CART-style binary tree. kind='gini' for classification (leaf = share of positives),
    kind='sse' for regression (leaf = mean). max_features: columns tried per node (None = all),
    drawn with the generator g."""
    def __init__(self, max_depth=4, min_leaf=5, kind="gini", max_features=None, g=None):
        self.max_depth, self.min_leaf, self.kind = max_depth, min_leaf, kind
        self.max_features, self.g = max_features, g

    def fit(self, X, y, w=None):
        self.nodes = []                       # (feature, threshold, left, right, value)
        self._grow(X, y.astype(float), np.arange(len(X)), 0)
        return self

    def _grow(self, X, y, idx, depth):
        me = len(self.nodes)
        self.nodes.append(None)
        value = float(y[idx].mean())
        best = None
        if depth < self.max_depth and len(idx) >= 2 * self.min_leaf and (self.kind == "sse" or 0 < value < 1):
            cols = range(X.shape[1])
            if self.max_features:
                cols = sorted(shuffled(range(X.shape[1]), self.g)[:self.max_features])
            for j in cols:
                r = _best_split(X[idx, j], y[idx], None, self.kind, self.min_leaf)
                if r and r[0] > 1e-12 and (best is None or r[0] > best[0] + 1e-12):
                    best = (r[0], j, r[1])
        if best is None:
            self.nodes[me] = (-1, 0.0, -1, -1, value)
            return me
        _, j, thr = best
        go_left = X[idx, j] <= thr
        left = self._grow(X, y, idx[go_left], depth + 1)
        right = self._grow(X, y, idx[~go_left], depth + 1)
        self.nodes[me] = (j, thr, left, right, value)
        return me

    def predict_value(self, X):
        out = np.empty(len(X))
        for i, row in enumerate(X):
            k = 0
            while self.nodes[k][0] >= 0:
                j, thr, left, right, _ = self.nodes[k]
                k = left if row[j] <= thr else right
            out[i] = self.nodes[k][4]
        return out

    def predict_proba(self, X):
        return self.predict_value(X)

    def predict(self, X):
        return (self.predict_value(X) >= 0.5).astype(int)


class Forest:
    """Random forest (Breiman 2001): each tree is grown on a bootstrap sample of the rows and tries a
    random subset of max_features columns at every node; the forest averages the trees' leaf shares."""
    def __init__(self, n_trees=50, max_depth=8, min_leaf=3, max_features=None, seed=1):
        self.n_trees, self.max_depth, self.min_leaf = n_trees, max_depth, min_leaf
        self.max_features, self.seed = max_features, seed

    def fit(self, X, y):
        g = Rng(self.seed)
        m = self.max_features or max(1, int(math.sqrt(X.shape[1])))
        self.trees = []
        for _ in range(self.n_trees):
            rows = np.array([g.index(len(X)) for _ in range(len(X))])
            t = Tree(self.max_depth, self.min_leaf, "gini", m, g).fit(X[rows], y[rows])
            self.trees.append(t)
        return self

    def predict_proba(self, X, n=None):
        return np.mean([t.predict_value(X) for t in self.trees[:n]], axis=0)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


class Boosting:
    """Gradient boosting for the log loss (Friedman 2001): start from the log-odds of the base rate; each
    round fits a small regression tree to the residuals y - p and adds lr times its output to the score.
    (A plain gradient step per leaf; production libraries add a Newton step and regularization.)"""
    def __init__(self, n_rounds=100, lr=0.1, max_depth=3, min_leaf=10):
        self.n_rounds, self.lr, self.max_depth, self.min_leaf = n_rounds, lr, max_depth, min_leaf

    def fit(self, X, y):
        p0 = min(max(float(y.mean()), 1e-6), 1 - 1e-6)
        self.f0 = math.log(p0 / (1 - p0))
        f = np.full(len(X), self.f0)
        self.trees = []
        for _ in range(self.n_rounds):
            p = 1.0 / (1.0 + np.exp(-f))
            t = Tree(self.max_depth, self.min_leaf, "sse").fit(X, y - p)
            f += self.lr * t.predict_value(X)
            self.trees.append(t)
        return self

    def predict_proba(self, X, rounds=None):
        f = np.full(len(X), self.f0)
        for t in self.trees[:rounds]:
            f += self.lr * t.predict_value(X)
        return 1.0 / (1.0 + np.exp(-f))

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


# ---------------------------------------------------------------- metrics and cross-validation

def confusion(y, yhat):
    tp = int(((y == 1) & (yhat == 1)).sum())
    fp = int(((y == 0) & (yhat == 1)).sum())
    fn = int(((y == 1) & (yhat == 0)).sum())
    tn = int(((y == 0) & (yhat == 0)).sum())
    return tp, fp, fn, tn


def scores(y, yhat):
    tp, fp, fn, tn = confusion(y, yhat)
    n = tp + fp + fn + tn
    rec = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
    return {"acc": (tp + tn) / n, "bal": (rec + spec) / 2, "prec": prec, "rec": rec, "f1": f1}


def cross_validate(make_model, X, y, splits, threshold="prior"):
    """Fits a fresh model (make_model()) on each training part and scores it on its test part.
    threshold: a number, or "prior" = flag a row when its predicted probability is at least the share
    of positives in that fold's training part (learned from the training part only).
    Returns the list of per-fold score dictionaries."""
    out = []
    for tr, te in splits:
        m = make_model().fit(X[tr], y[tr])
        t = float(y[tr].mean()) if threshold == "prior" else threshold
        yhat = (m.predict_proba(X[te]) >= t).astype(int)
        out.append(scores(y[te], yhat))
    return out


def mean_sd(values):
    """Mean and sample standard deviation (n - 1 in the denominator) of the fold scores."""
    v = np.array(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def summary(folds, key):
    m, s = mean_sd([f[key] for f in folds])
    return f"{m:.3f} ± {s:.3f}"

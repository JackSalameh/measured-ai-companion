"""Chapter 7 (Volume III), part A tools: the CWRU feature table of Volume II, a within-record time split,
the forests and the rule of Volume II chapter 3, and split conformal prediction sets.

Units: every fault location and diameter is one bearing, recorded at the four motor loads (Volume II,
chapter 3). Training at one load and testing at another therefore changes the operating condition while
keeping the bearing: it isolates the load shift, and it is an optimistic test, since the test bearing was
seen in training at another load. Within each record the first half of the segments is the training
pool (its first two thirds fit the model, its last third calibrates the conformal sets) and the second half
is the test pool, so no segment, and no stretch of signal next to a training segment, is ever tested."""
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(next(q for q in pathlib.Path(__file__).resolve().parents if (q / "series_paths.py").exists())))
import series_paths as SP  # noqa: E402
B2 = SP.volume(2)
sys.path.insert(0, str(B2 / "ch03" / "workbench"))
import cwru  # noqa: E402
import mlkit  # noqa: E402

CLASSES = ["IR", "B", "OR"]
GENERIC = list(range(4)) + list(range(7, 13))     # rms, kurtosis, crest, skewness, six band shares
PHYSICS = [4, 5, 6]                               # envelope ratios at BPFI, BPFO and twice the ball spin
ALL = list(range(13))


def table():
    """13 features per segment and (file, location, diameter, load, position in record, record length)."""
    f = HERE / "out" / "features13.npz"
    if not f.exists():
        X, meta = cwru.table()
        f.parent.mkdir(exist_ok=True)
        np.savez(f, X=X, meta=meta.astype(str))
    z = np.load(f)
    X, meta = z["X"], z["meta"]
    keep = meta[:, 1] != "N"
    X, meta = X[keep], meta[keep]
    files = meta[:, 0].astype(int)
    pos = np.zeros(len(files), int)
    n = np.zeros(len(files), int)
    for fl in np.unique(files):
        s = np.where(files == fl)[0]
        pos[s] = np.arange(len(s))
        n[s] = len(s)
    y = np.array([CLASSES.index(c) for c in meta[:, 1]])
    return X, y, files, meta[:, 2].astype(int), meta[:, 3].astype(int), pos, n


def pools(pos, n):
    """fit: first 2/3 of the first half; cal: last 1/3 of the first half; test: second half."""
    half = n // 2
    fit = pos < (2 * half) // 3
    cal = (pos >= (2 * half) // 3) & (pos < half)
    test = pos >= half
    return fit, cal, test


def forest_scores(Xtr, ytr, Xte, cols, seed=31):
    """One-vs-rest forests of Volume II (30 trees, depth 8, leaf 3), one per class; the three scores are
    divided by their sum to give class probabilities (equal thirds when all three are zero)."""
    S = np.array([mlkit.Forest(n_trees=30, max_depth=8, min_leaf=3, seed=seed + c)
                  .fit(Xtr[:, cols], (ytr == c).astype(int)).predict_proba(Xte[:, cols]) for c in range(3)]).T
    tot = S.sum(axis=1, keepdims=True)
    return np.where(tot > 0, S / np.where(tot > 0, tot, 1), 1 / 3)


def rule_scores(X):
    """The rule of Volume II: the class of the largest envelope ratio (inner race, outer race, ball);
    returned as probabilities with all weight on the chosen class."""
    k = np.argmax(X[:, PHYSICS][:, [0, 2, 1]], axis=1)       # columns reordered to IR, B, OR
    P = np.zeros((len(X), 3))
    P[np.arange(len(X)), k] = 1.0
    return P


def balanced(y, p):
    return float(np.mean([np.mean(p[y == c] == c) for c in np.unique(y)]))


def conformal_threshold(p_cal_true, alpha):
    """Split conformal (Angelopoulos and Bates): scores s = 1 - p(true class) on n calibration points;
    q = the ceil((n + 1)(1 - alpha))-th smallest score (infinite if that rank exceeds n)."""
    s = np.sort(1 - np.asarray(p_cal_true))
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))
    return np.inf if k > n else float(s[k - 1])


def conformal_sets(P, q):
    """Prediction set: every class whose score 1 - p is at most q."""
    return (1 - P) <= q + 1e-12


def wilson(k, n, z=1.959964):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def with_speed(X, files, factor):
    """The 13 features recomputed with a wrong shaft speed, each record's own speed times `factor`, as if
    the speed used by the physics part were mismeasured. Only the three envelope ratios depend on it."""
    out = X.copy()
    for fl in np.unique(files):
        x, fr = cwru.load(int(fl))
        rows = np.where(files == fl)[0]
        for r, seg in zip(rows, cwru.segments(x)):
            out[r] = cwru.features(seg, fr * factor)
    return out

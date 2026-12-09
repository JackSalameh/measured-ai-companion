"""Raw CWRU segments and the held-out-size folds for chapter 4 (the same records and folds as chapter 3).

Each fault record is cut into segments of 2,048 samples (as in chapter 3) and each segment is standardized
to mean 0 and standard deviation 1, so the network sees the shape of the vibration, not its level.
Cached in out/segments.npz after the first run.
"""
import pathlib

import numpy as np

import nn

cwru = nn.cwru
OUT = pathlib.Path(__file__).parent / "out"
CLASSES = ["IR", "B", "OR"]


def segments():
    OUT.mkdir(exist_ok=True)
    f = OUT / "segments.npz"
    if f.exists():
        z = np.load(f)            # plain arrays only: no pickled objects are loaded
        return z["X"], z["y"], z["meta"]
    X, y, meta = [], [], []
    for rec, loc, dia, load in cwru.CATALOGUE:
        if loc == "N":
            continue
        x, _ = cwru.load(rec)
        for s in cwru.segments(x):
            X.append((s - s.mean()) / s.std())
            y.append(CLASSES.index(loc))
            meta.append((rec, loc, dia, load))
    X = np.array(X)[:, None, :]
    y, meta = np.array(y), np.array(meta).astype(str)   # record, location, diameter, load, as text
    np.savez(f, X=X, y=y, meta=meta)
    return X, y, meta


def size_folds(meta):
    dia = meta[:, 2].astype(int)
    return [(d, np.flatnonzero(dia != d), np.flatnonzero(dia == d)) for d in (7, 14, 21, 28)]


def balanced(y, p):
    return float(np.mean([np.mean(p[y == c] == c) for c in np.unique(y)]))

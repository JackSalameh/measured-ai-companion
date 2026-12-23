"""Synthetic sequence tasks for chapter 4 (Volume III). Seeds 4101 onward.

A sequence has N = 10 tokens from a vocabulary of 16: tokens 0 to 3 are four markers, 4 to 15 are filler.
Each sequence holds between 3 and 6 markers. Two labels are defined on the same sequences:
  task A ("most"):  the marker that occurs most often (sequences with a tie are redrawn);
  task B ("first"): the marker that occurs first.
Task A can be read from counts alone; task B needs positions, which only attention can combine."""
import numpy as np

from trainkit import Rng

VOCAB, N, MARKERS = 16, 10, 4


def make(n_seq, seed):
    g = Rng(seed)
    X = np.zeros((n_seq, N), dtype=int)
    yA = np.zeros(n_seq, dtype=int)
    yB = np.zeros(n_seq, dtype=int)
    i = 0
    while i < n_seq:
        k = 3 + g.index(4)
        seq = [4 + g.index(12) for _ in range(N)]
        pos = []
        while len(pos) < k:
            p = g.index(N)
            if p not in pos:
                pos.append(p)
        for p in pos:
            seq[p] = g.index(MARKERS)
        cnt = np.bincount([t for t in seq if t < MARKERS], minlength=MARKERS)
        if (cnt == cnt.max()).sum() > 1:
            continue
        X[i] = seq
        yA[i] = int(cnt.argmax())
        yB[i] = next(t for t in seq if t < MARKERS)
        i += 1
    return X, yA, yB

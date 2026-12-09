"""One isolation tree by hand (chapter 6, Volume II): eight values of log10(amount), one tree grown with the
series generator (seed 61), the path length of every point, and the score with that single tree."""
import numpy as np

import anomaly6 as an

x = np.array([[2.6], [2.7], [2.8], [2.9], [2.95], [3.0], [3.1], [4.6]])


def show(node, depth=0):
    if node[0] == "leaf":
        print("  " + "  " * depth + f"leaf with {node[1]} point(s), depth {depth}, correction c({node[1]}) = {an.c(node[1]):.3f}")
        return
    _, q, p, left, right = node
    print("  " + "  " * depth + f"split at {p:.3f}")
    show(left, depth + 1)
    show(right, depth + 1)


f = an.IsolationForest(t=1, psi=8, seed=61)
f.fit(x)
print("One isolation tree on 8 values of log10(amount), subsample 8 (all), height limit 3; seed 61")
show(f.trees[0])
h = [f._path(v, f.trees[0], 0) for v in x]
print("  value   " + " ".join(f"{v[0]:5.2f}" for v in x))
print("  h(x)    " + " ".join(f"{v:5.2f}" for v in h))
print(f"  c(8) = {an.c(8):.3f}; score 2^(-h/c(8)): " + " ".join(f"{2 ** (-v / an.c(8)):.3f}" for v in h))

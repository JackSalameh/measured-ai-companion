"""Finite-difference check of every hand-written gradient in trainkit (encoder, head, adapters, soft targets)."""
import numpy as np

import trainkit as tk

m = tk.Model(vocab=12, n=6, d=8, hidden=10, seed=4001)
m.add_head("t", 3)
m.add_lora(("Wq", "Wv"), r=2, alpha=3, seed=4002)   # scale alpha / r = 1.5, so the scale is exercised
g = tk.Rng(4003)
for k in m.lora:
    m.lora[k]["B"] = tk.normals(g, m.lora[k]["B"].shape, 0.3)   # nonzero so that dA is tested
T = np.array([[g.index(12) for _ in range(6)] for _ in range(5)])
y = np.array([g.index(3) for _ in range(5)])
soft = tk.softmax(tk.normals(g, (5, 3), 1.0))


def loss(use_soft):
    lg, _ = m.forward(T, "t")
    return tk.xent(lg, y, soft if use_soft else None, 2.0 if use_soft else 1.0)[0]


worst = worst_abs = 0.0
for use_soft in (False, True):
    lg, c = m.forward(T, "t")
    _, d = tk.xent(lg, y, soft if use_soft else None, 2.0 if use_soft else 1.0)
    ge, gh, gl = m.backward(d, c)
    groups = [(m.p, ge), (m.heads["t"], gh)] + [(m.lora[k], gl[k]) for k in m.lora]
    for P, G in groups:
        for name, arr in P.items():
            for flat in range(0, arr.size, max(1, arr.size // 7)):
                i = np.unravel_index(flat, arr.shape)
                old = arr[i]
                arr[i] = old + 1e-6
                up = loss(use_soft)
                arr[i] = old - 1e-6
                dn = loss(use_soft)
                arr[i] = old
                num = (up - dn) / 2e-6
                worst = max(worst, abs(num - G[name][i]) / max(1e-4, abs(num) + abs(G[name][i])))
                worst_abs = max(worst_abs, abs(num - G[name][i]))
print(f"largest difference between analytic and numerical gradients: {worst_abs:.2e} absolute, {worst:.2e} relative")

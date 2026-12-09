"""Check backpropagation against finite differences (chapter 4, section on training).

Three random segments (series generator, seed 7) and the network with initial weights of seed 9. For three
entries of every parameter array (first, middle, last), the gradient from backpropagation is compared with
the central difference (L(w + h) - L(w - h)) / 2h, h = 1e-5. Relative error = |a - b| / (|a| + |b|).
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import cnn  # noqa: E402
import nn  # noqa: E402


def check():
    g = nn.Rng(7)
    net = cnn.make(9)
    X = np.array([g.normal(0, 1) for _ in range(3 * 2048)]).reshape(3, 1, 2048)
    y = np.array([0, 2, 1])
    _, d, _ = nn.softmax_xent(net.forward(X, train=True), y)
    net.backward(d)
    rows = []
    for j, (layer, k) in enumerate(net.params()):
        flat, grad = layer.p[k].reshape(-1), layer.g[k].reshape(-1)
        worst = 0.0
        for i in (0, flat.size // 2, flat.size - 1):
            old = flat[i]
            flat[i] = old + 1e-5
            lp = nn.softmax_xent(net.forward(X), y)[0]
            flat[i] = old - 1e-5
            lm = nn.softmax_xent(net.forward(X), y)[0]
            flat[i] = old
            num = (lp - lm) / 2e-5
            worst = max(worst, abs(num - grad[i]) / max(1e-12, abs(num) + abs(grad[i])))
        rows.append((f"{type(layer).__name__} {k}", flat.size, worst))
    return rows


if __name__ == "__main__":
    rows = check()
    print("Gradient check: backpropagation against central differences (h = 1e-5), 3 entries per array")
    for name, n, w in rows:
        print(f"  {name:12s} {n:5d} values   largest relative error {w:.1e}")
    print(f"  largest over all arrays {max(r[2] for r in rows):.1e}")

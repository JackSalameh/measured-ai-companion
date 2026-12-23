"""A small multilayer perceptron in NumPy for chapter 13 (Volume III), with the input gradient needed for
adversarial examples. Data: the 8 x 8 handwritten digits bundled with scikit-learn (1,797 images, a copy of the UCI
'Optical Recognition of Handwritten Digits' test set), scaled to [0, 1]."""
import numpy as np
from sklearn.datasets import load_digits


def data(seed=1301, test_share=1 / 3):
    d = load_digits()
    x = d.data / 16.0
    y = d.target.astype(int)
    rng = np.random.default_rng(seed)
    test = np.zeros(len(y), bool)
    for c in range(10):                      # stratified split
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        test[idx[:round(len(idx) * test_share)]] = True
    return x[~test], y[~test], x[test], y[test]


class MLP:
    def __init__(self, hidden=32, seed=0):
        g = np.random.default_rng(seed)
        self.W1 = g.normal(0, np.sqrt(2 / 64), (64, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = g.normal(0, np.sqrt(1 / hidden), (hidden, 10))
        self.b2 = np.zeros(10)
        self.seed = seed

    def hidden(self, x):
        return np.maximum(0, x @ self.W1 + self.b1)

    def logits(self, x):
        return self.hidden(x) @ self.W2 + self.b2

    def predict(self, x):
        return self.logits(x).argmax(1)

    def fit(self, x, y, epochs=60, lr=0.05, batch=32, wd=1e-4):
        g = np.random.default_rng(self.seed + 1000)
        Y = np.eye(10)[y]
        params = [self.W1, self.b1, self.W2, self.b2]
        vel = [np.zeros_like(p) for p in params]
        for _ in range(epochs):
            order = g.permutation(len(y))
            for s in range(0, len(y), batch):
                i = order[s:s + batch]
                xb, yb = x[i], Y[i]
                z1 = xb @ self.W1 + self.b1
                h = np.maximum(0, z1)
                z = h @ self.W2 + self.b2
                p = np.exp(z - z.max(1, keepdims=True))
                p /= p.sum(1, keepdims=True)
                dz = (p - yb) / len(i)
                gW2 = h.T @ dz + wd * self.W2
                gb2 = dz.sum(0)
                dh = dz @ self.W2.T * (z1 > 0)
                gW1 = xb.T @ dh + wd * self.W1
                gb1 = dh.sum(0)
                for k, (prm, gr) in enumerate(zip(params, (gW1, gb1, gW2, gb2))):
                    vel[k] = 0.9 * vel[k] - lr * gr
                    prm += vel[k]
        return self

    def input_grad(self, x, y):
        """Gradient of the cross-entropy loss with respect to the input."""
        z1 = x @ self.W1 + self.b1
        h = np.maximum(0, z1)
        z = h @ self.W2 + self.b2
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        dz = p - np.eye(10)[y]
        dh = dz @ self.W2.T * (z1 > 0)
        return dh @ self.W1.T


class Softmax:
    """Multinomial logistic regression trained the same way (no hidden layer)."""
    def __init__(self, seed=0):
        self.W = np.zeros((64, 10))
        self.b = np.zeros(10)
        self.seed = seed

    def logits(self, x):
        return x @ self.W + self.b

    def predict(self, x):
        return self.logits(x).argmax(1)

    def fit(self, x, y, epochs=60, lr=0.1, batch=32, wd=1e-4):
        g = np.random.default_rng(self.seed + 2000)
        Y = np.eye(10)[y]
        for _ in range(epochs):
            order = g.permutation(len(y))
            for s in range(0, len(y), batch):
                i = order[s:s + batch]
                z = x[i] @ self.W + self.b
                p = np.exp(z - z.max(1, keepdims=True))
                p /= p.sum(1, keepdims=True)
                dz = (p - Y[i]) / len(i)
                self.W -= lr * (x[i].T @ dz + wd * self.W)
                self.b -= lr * dz.sum(0)
        return self


TRIGGER = [55, 62, 63]          # pixels (row, col) = (6, 7), (7, 6), (7, 7): a small corner pattern


def stamp(x):
    x = x.copy()
    x[:, TRIGGER] = 1.0
    return x


def poison(x, y, share, target, seed):
    """Stamp the trigger on `share` of the training images whose label is not the target, and relabel them."""
    g = np.random.default_rng(seed)
    cand = np.flatnonzero(y != target)
    k = round(share * len(y))
    idx = g.choice(cand, size=k, replace=False)
    xp, yp = x.copy(), y.copy()
    xp[idx] = stamp(x[idx])
    yp[idx] = target
    mark = np.zeros(len(y), bool)
    mark[idx] = True
    return xp, yp, mark

"""nn: a small neural-network toolkit in NumPy for chapter 4 of Volume II.

Layers keep their parameters in self.p and their gradients in self.g (same keys), so that one optimizer
can update every layer. Shapes: signals are (batch, channels, length); dense data are (batch, features).
All random draws (initial weights, dropout masks, shuffles, augmentation) come from the series generator
Rng, so a run is the same on every computer.
"""
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ch03" / "workbench"))
import cwru  # noqa: E402,F401
from cwru import mlkit  # noqa: E402

Rng = mlkit.Rng


def normals(g, n, sd):
    return np.array([g.normal(0.0, sd) for _ in range(n)])


class Dense:
    def __init__(self, n_in, n_out, g):
        self.p = {"W": normals(g, n_in * n_out, math.sqrt(2.0 / n_in)).reshape(n_in, n_out), "b": np.zeros(n_out)}

    def forward(self, x, train=False):
        self.x = x
        return x @ self.p["W"] + self.p["b"]

    def backward(self, d):
        self.g = {"W": self.x.T @ d, "b": d.sum(0)}
        return d @ self.p["W"].T


class ReLU:
    p = {}

    def forward(self, x, train=False):
        self.mask = x > 0
        return x * self.mask

    def backward(self, d):
        return d * self.mask


class Dropout:
    """Inverted dropout: in training each unit is kept with probability keep and scaled by 1/keep, so
    nothing changes at test time."""
    p = {}

    def __init__(self, keep, g):
        self.keep, self.g_ = keep, g

    def forward(self, x, train=False):
        if not train or self.keep >= 1.0:
            self.mask = None
            return x
        u = np.array([self.g_.uniform() for _ in range(x.size)]).reshape(x.shape)
        self.mask = (u < self.keep) / self.keep
        return x * self.mask

    def backward(self, d):
        return d if self.mask is None else d * self.mask


class Conv1D:
    """out[b, f, t] = sum_{c,k} W[f, c, k] x[b, c, t*stride + k] + bias[f]  (no padding).
    Output length: floor((L - K) / stride) + 1."""
    def __init__(self, c_in, n_filters, kernel, stride, g):
        self.C, self.F, self.K, self.s = c_in, n_filters, kernel, stride
        fan_in = c_in * kernel
        self.p = {"W": normals(g, n_filters * fan_in, math.sqrt(2.0 / fan_in)).reshape(n_filters, c_in, kernel),
                  "b": np.zeros(n_filters)}

    def _cols(self, x):
        B, C, L = x.shape
        T = (L - self.K) // self.s + 1
        sb, sc, sl = x.strides
        cols = np.lib.stride_tricks.as_strided(x, shape=(B, T, C, self.K), strides=(sb, sl * self.s, sc, sl))
        return cols.reshape(B, T, C * self.K), T

    def forward(self, x, train=False):
        self.shape = x.shape
        self.cols, T = self._cols(np.ascontiguousarray(x))
        W = self.p["W"].reshape(self.F, -1)
        out = self.cols @ W.T + self.p["b"]              # (B, T, F)
        return out.transpose(0, 2, 1)

    def backward(self, d):
        dT = d.transpose(0, 2, 1)                          # (B, T, F)
        B, T, _ = dT.shape
        W = self.p["W"].reshape(self.F, -1)
        self.g = {"W": np.tensordot(dT, self.cols, axes=([0, 1], [0, 1])).reshape(self.p["W"].shape),
                  "b": dT.sum((0, 1))}
        dcols = (dT @ W).reshape(B, T, self.C, self.K)
        dx = np.zeros(self.shape)
        for k in range(self.K):
            dx[:, :, k:k + self.s * (T - 1) + 1:self.s] += dcols[:, :, :, k].transpose(0, 2, 1)
        return dx


class MaxPool1D:
    p = {}

    def __init__(self, size):
        self.k = size

    def forward(self, x, train=False):
        B, C, L = x.shape
        T = L // self.k
        r = x[:, :, :T * self.k].reshape(B, C, T, self.k)
        self.arg = r.argmax(-1)
        self.shape, self.T = x.shape, T
        return r.max(-1)

    def backward(self, d):
        B, C, L = self.shape
        dx = np.zeros((B, C, self.T, self.k))
        np.put_along_axis(dx, self.arg[..., None], d[..., None], axis=-1)
        out = np.zeros(self.shape)
        out[:, :, :self.T * self.k] = dx.reshape(B, C, -1)
        return out


class GlobalAvgPool:
    p = {}

    def forward(self, x, train=False):
        self.L = x.shape[2]
        return x.mean(2)

    def backward(self, d):
        return np.repeat(d[:, :, None], self.L, axis=2) / self.L


def softmax_xent(z, y):
    """Mean cross-entropy of logits z (B, K) for labels y, and its gradient with respect to z."""
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    B = len(y)
    loss = -np.mean(np.log(p[np.arange(B), y] + 1e-300))
    d = p.copy()
    d[np.arange(B), y] -= 1
    return loss, d / B, p


class Net:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, x, train=False):
        for layer in self.layers:
            x = layer.forward(x, train)
        return x

    def backward(self, d):
        for layer in reversed(self.layers):
            d = layer.backward(d)

    def params(self):
        return [(layer, k) for layer in self.layers for k in layer.p]

    def n_params(self):
        return int(sum(layer.p[k].size for layer, k in self.params()))

    def predict(self, X, batch=256):
        return np.concatenate([self.forward(X[i:i + batch]).argmax(1) for i in range(0, len(X), batch)])

    def loss(self, X, y, batch=256):
        tot = 0.0
        for i in range(0, len(X), batch):
            l, _, _ = softmax_xent(self.forward(X[i:i + batch]), y[i:i + batch])
            tot += l * len(y[i:i + batch])
        return tot / len(y)


class SGD:
    """theta <- theta - lr * (grad + wd * theta)  (weight decay as an L2 term; for plain SGD the two coincide)."""
    def __init__(self, lr, wd=0.0):
        self.lr, self.wd = lr, wd

    def step(self, net):
        for layer, k in net.params():
            layer.p[k] -= self.lr * (layer.g[k] + self.wd * layer.p[k] * (k == "W"))


class Momentum:
    """v <- mu v + grad;  theta <- theta - lr v   (heavy-ball momentum)."""
    def __init__(self, lr, mu=0.9, wd=0.0):
        self.lr, self.mu, self.wd, self.v = lr, mu, wd, {}

    def step(self, net):
        for layer, k in net.params():
            g = layer.g[k] + self.wd * layer.p[k] * (k == "W")
            v = self.v.get((id(layer), k), 0.0) * self.mu + g
            self.v[(id(layer), k)] = v
            layer.p[k] -= self.lr * v


class Adam:
    """Kingma and Ba (2015), Algorithm 1: m <- b1 m + (1-b1) g; v <- b2 v + (1-b2) g^2;
    theta <- theta - lr * m_hat / (sqrt(v_hat) + eps) with bias corrections 1-b1^t, 1-b2^t.
    wd, if set, is decoupled weight decay (Loshchilov and Hutter): theta <- theta - lr * wd * theta."""
    def __init__(self, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.0):
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, b1, b2, eps, wd
        self.m, self.v, self.t = {}, {}, 0

    def step(self, net):
        self.t += 1
        for layer, k in net.params():
            key, g = (id(layer), k), layer.g[k]
            m = self.b1 * self.m.get(key, 0.0) + (1 - self.b1) * g
            v = self.b2 * self.v.get(key, 0.0) + (1 - self.b2) * g * g
            self.m[key], self.v[key] = m, v
            mh, vh = m / (1 - self.b1 ** self.t), v / (1 - self.b2 ** self.t)
            layer.p[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)
            if self.wd and k == "W":
                layer.p[k] -= self.lr * self.wd * layer.p[k]


def train(net, opt, X, y, epochs, batch, g, Xval=None, yval=None, patience=None, augment=None):
    """Mini-batch training. Each epoch shuffles the rows with the generator g. Returns the history
    [(epoch, training loss over the epoch, validation loss)] and, with patience, restores the weights of
    the epoch with the lowest validation loss (early stopping)."""
    hist, best, best_state, wait = [], math.inf, None, 0
    n = len(X)
    for ep in range(1, epochs + 1):
        order = np.array(mlkit.shuffled(range(n), g))
        tot = 0.0
        for i in range(0, n, batch):
            idx = order[i:i + batch]
            xb = X[idx] if augment is None else augment(X[idx], g)
            loss, d, _ = softmax_xent(net.forward(xb, train=True), y[idx])
            net.backward(d)
            opt.step(net)
            tot += loss * len(idx)
        vl = net.loss(Xval, yval) if Xval is not None else float("nan")
        hist.append((ep, tot / n, vl))
        if patience is not None:
            if vl < best - 1e-9:
                best, wait = vl, 0
                best_state = [(layer, k, layer.p[k].copy()) for layer, k in net.params()]
            else:
                wait += 1
                if wait >= patience:
                    break
    if patience is not None and best_state:
        for layer, k, val in best_state:
            layer.p[k] = val
    return hist

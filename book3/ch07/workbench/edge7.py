"""Chapter 7 (Volume III), edge tools: the 1-D network of Volume II chapter 4, its size and operation
count, and simulated 8-bit quantization (values stored as integers with one scale per tensor, computed back
in floating point: "fake quantization").

Weights: symmetric per-tensor int8, scale = max|W| / 127, q = round(W / scale) clipped to [-127, 127].
Biases stay 32-bit, as in Jacob et al. (2018). Activations (optional): the network input and every ReLU
output are quantized per tensor with ranges measured on the training segments (input symmetric int8,
ReLU outputs unsigned 0..255)."""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(next(q for q in pathlib.Path(__file__).resolve().parents if (q / "series_paths.py").exists())))
import series_paths as SP  # noqa: E402
B2 = SP.volume(2)
sys.path.insert(0, str(B2 / "ch04" / "workbench"))
import cnn  # noqa: E402
import nn  # noqa: E402


def standardized_segments(files_in_order):
    """Each segment standardized to mean 0 and SD 1 (Volume II, chapter 4), in the order of shift7.table."""
    cw = nn.cwru
    X = []
    for fl in files_in_order:
        x, _ = cw.load(int(fl))
        for s in cw.segments(x):
            X.append((s - s.mean()) / s.std())
    return np.array(X)[:, None, :]


def train(X, y, seed=711, epochs=20):
    net = cnn.make(seed)
    nn.train(net, nn.Adam(0.003), X, y, epochs, 32, nn.Rng(seed + 1))
    return net


def macs(L=2048):
    l1, p1, l2, _ = cnn.shapes(L)
    conv1 = 8 * l1 * 1 * 64
    conv2 = 16 * l2 * 8 * 8
    dense = 16 * 3
    return conv1, conv2, dense


def q_sym(a, bits=8):
    m = (2 ** (bits - 1)) - 1
    s = float(np.max(np.abs(a))) / m if np.max(np.abs(a)) > 0 else 1.0
    return np.clip(np.round(a / s), -m, m) * s


def q_unsigned(a, hi, bits=8):
    m = 2 ** bits - 1
    s = hi / m if hi > 0 else 1.0
    return np.clip(np.round(a / s), 0, m) * s


def quantized_copy(net):
    """A copy of the network whose weight tensors hold int8-representable values; biases unchanged."""
    import copy
    q = copy.deepcopy(net)
    for layer in q.layers:
        if "W" in getattr(layer, "p", {}):
            layer.p["W"] = q_sym(layer.p["W"])
    return q


def act_ranges(net, X):
    """Largest |input| and the largest output of each ReLU on the calibration segments."""
    r = {"in": float(np.max(np.abs(X)))}
    x = X
    for i, layer in enumerate(net.layers):
        x = layer.forward(x)
        if isinstance(layer, nn.ReLU):
            r[i] = float(x.max())
    return r


def predict_qa(net, X, ranges, batch=256):
    """Forward pass with the input and every ReLU output quantized to 8 bits."""
    out = []
    for i0 in range(0, len(X), batch):
        x = np.clip(np.round(X[i0:i0 + batch] / (ranges["in"] / 127)), -127, 127) * (ranges["in"] / 127)
        for i, layer in enumerate(net.layers):
            x = layer.forward(x)
            if isinstance(layer, nn.ReLU):
                x = q_unsigned(x, ranges[i])
        out.append(x.argmax(1))
    return np.concatenate(out)

"""G5 support: a network state and a batch for MATLAB's automatic differentiation check.

Writes out/g5_ch4.mat with the weights of cnn.make(411) after 5 training steps (so they are not the
initial ones), a batch of 8 segments with labels, and the loss, logits and gradients computed by nn.py.
wb2_4_check.m recomputes loss and gradients with dlconv, maxpool, fullyconnect, crossentropy and
dlgradient (Deep Learning Toolbox) and prints the largest relative differences.
"""
import pathlib
import sys

import numpy as np
import scipy.io as sio

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import cnn  # noqa: E402
import data4  # noqa: E402
import nn  # noqa: E402

X, y, meta = data4.segments()
net = cnn.make(411)
opt = nn.Adam(0.003)
for i in range(5):
    xb, yb = X[i * 32:(i + 1) * 32], y[i * 32:(i + 1) * 32]
    _, d, _ = nn.softmax_xent(net.forward(xb, True), yb)
    net.backward(d)
    opt.step(net)
idx = np.array([0, 400, 900, 1300, 1700, 2000, 2300, 2590])
xb, yb = X[idx], y[idx]
z = net.forward(xb)
loss, d, _ = nn.softmax_xent(z, yb)
net.backward(d)
c1, c2, de = net.layers[0], net.layers[3], net.layers[6]
out = {"x": xb, "y": yb.astype(float), "W1": c1.p["W"], "b1": c1.p["b"], "W2": c2.p["W"], "b2": c2.p["b"],
       "W3": de.p["W"], "b3": de.p["b"], "loss": loss, "z": z,
       "gW1": c1.g["W"], "gb1": c1.g["b"], "gW2": c2.g["W"], "gb2": c2.g["b"], "gW3": de.g["W"], "gb3": de.g["b"]}
p = pathlib.Path("/mnt/user-data/outputs/matlab")
p.mkdir(parents=True, exist_ok=True)
sio.savemat(p / "g5_ch4.mat", out)
sio.savemat(pathlib.Path(__file__).parent / "out" / "g5_ch4.mat", out)
print(f"loss {loss:.12g}; batch labels {yb.tolist()}")

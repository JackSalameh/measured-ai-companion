"""WB2.4-a Training loop from scratch: how three optimizers lower the loss.

Network: the 1-D convolutional network of this chapter (cnn.make, 1,611 parameters) on raw segments.
Data: the 2,595 fault segments, split at random into 80% training and 20% validation (stratified, seed 401).
This split shares bearings between the two parts on purpose: the experiment studies optimization, how fast
and how far each optimizer lowers the training loss; generalization to new bearings is WB2.4-b's subject.
Every run starts from the same initial weights (seed 402) and sees the same mini-batches of 32 in the same
order (shuffle seed 403) for 12 epochs. Two learning rates per optimizer; momentum 0.9 is run at one tenth
of SGD's rates, because on a steady gradient its step is lr / (1 - 0.9). The last two rows multiply every
gradient by 10 before the update, as a loss written in other units would.
"""
import copy
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import cnn  # noqa: E402
import data4  # noqa: E402
import nn  # noqa: E402


class Scaled:
    """Wraps an optimizer and multiplies every gradient by c before its step."""
    def __init__(self, opt, c):
        self.opt, self.c = opt, c

    def step(self, net):
        for layer, k in net.params():
            layer.g[k] = layer.g[k] * self.c
        self.opt.step(net)


RUNS = [("SGD, lr 0.05", lambda: nn.SGD(0.05)), ("SGD, lr 0.01", lambda: nn.SGD(0.01)),
        ("momentum 0.9, lr 0.005", lambda: nn.Momentum(0.005, 0.9)), ("momentum 0.9, lr 0.001", lambda: nn.Momentum(0.001, 0.9)),
        ("Adam, lr 0.003", lambda: nn.Adam(0.003)), ("Adam, lr 0.001", lambda: nn.Adam(0.001)),
        ("SGD, lr 0.01, gradients x 10", lambda: Scaled(nn.SGD(0.01), 10.0)),
        ("Adam, lr 0.001, gradients x 10", lambda: Scaled(nn.Adam(0.001), 10.0))]
EPOCHS = 12


def main():
    X, y, meta = data4.segments()
    tr, va = nn.mlkit.stratified_kfold(y, 5, seed=401)[0]
    base = cnn.make(402)
    print(f"WB2.4-a. {len(tr)} training and {len(va)} validation segments (random split, shared bearings); "
          f"network of {base.n_params()} parameters; {EPOCHS} epochs, batch 32")
    print(f"  {'optimizer':32s} {'training loss after epoch 1, 3, 6, 12':>40s} {'val loss':>9s} {'time':>6s}")
    out = {}
    for name, make_opt in RUNS:
        net = copy.deepcopy(base)
        t0 = time.time()
        hist = nn.train(net, make_opt(), X[tr], y[tr], EPOCHS, 32, nn.Rng(403), X[va], y[va])
        tl = [h[1] for h in hist]
        out[name] = hist
        cells = "  ".join(f"{tl[e - 1]:7.3f}" for e in (1, 3, 6, 12))
        print(f"  {name:32s} {cells:>40s} {hist[-1][2]:9.3f} {time.time() - t0:5.1f}s")
    return out


if __name__ == "__main__":
    main()

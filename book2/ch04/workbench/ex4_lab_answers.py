"""Answer to the chapter 4 lab: early stopping with a validation set of unseen bearings.

For each held-out fault size, one of the remaining sizes serves as validation (the next one in the list
7, 14, 21, 28, wrapping round), the network trains on the other two with early stopping (patience 3,
at most 20 epochs), and is then scored on the held-out size. Compare with WB2.4-b's early stopping,
whose validation segments came from the training bearings.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import cnn  # noqa: E402
import data4  # noqa: E402
import nn  # noqa: E402
import wb2_4_b_network_vs_baseline as wb  # noqa: E402

X, y, meta = data4.segments()
dia = meta[:, 2].astype(int)
sizes = (7, 14, 21, 28)
print("Lab. Early stopping with validation on an unseen bearing size (seed 411)")
accs = []
for i, d in enumerate(sizes):
    v = sizes[(i + 1) % 4]
    tr, va, te = np.flatnonzero((dia != d) & (dia != v)), np.flatnonzero(dia == v), np.flatnonzero(dia == d)
    net = cnn.make(411)
    hist = nn.train(net, nn.Adam(wb.LR), X[tr], y[tr], wb.EPOCHS, wb.BATCH, nn.Rng(411 + 2000), X[va], y[va], patience=3)
    best = int(np.argmin([h[2] for h in hist])) + 1
    a = data4.balanced(y[te], net.predict(X[te]))
    accs.append(a)
    print(f"  test {d} mils, validation {v} mils: stopped after {len(hist)} epochs, best epoch {best}, test balanced accuracy {a:.3f}")
print(f"  mean {np.mean(accs):.3f}")

"""Answer to the chapter 3 lab: held-out fault size, and in addition a held-out load.

Train on loads 0 to 2 of the other fault sizes; test on load 3 of the held-out size (same model as WB2.3-b).
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import wb2_3_b_split_audit as wb  # noqa: E402

X, meta, keep = wb.data()
Xf, mf = X[keep], meta[keep]
y = np.array([wb.CLASSES.index(c) for c in mf[:, 1]])
dia, load = mf[:, 2].astype(int), mf[:, 3].astype(int)
print("Lab. Held-out size; test on load 3 of the held-out size; train on all loads (as WB2.3-b) or on loads 0-2 only")
for label, train_loads in (("train on loads 0-3", (0, 1, 2, 3)), ("train on loads 0-2", (0, 1, 2))):
    accs, n_tr = [], []
    for d in (7, 14, 21, 28):
        tr = np.flatnonzero((dia != d) & np.isin(load, train_loads))
        te = np.flatnonzero((dia == d) & (load == 3))
        p = wb.fit_predict(Xf[tr], y[tr], Xf[te])
        accs.append(wb.balanced(y[te], p))
        n_tr.append(len(tr))
    print(f"  {label}: " + "  ".join(f"{d} mils {a:.3f}" for d, a in zip((7, 14, 21, 28), accs))
          + f"   mean {np.mean(accs):.3f}   training segments {min(n_tr)} to {max(n_tr)}")
print("  test records per fold: " + ", ".join(f"{d} mils {len(set(mf[(dia == d) & (load == 3), 0].tolist()))}" for d in (7, 14, 21, 28)))

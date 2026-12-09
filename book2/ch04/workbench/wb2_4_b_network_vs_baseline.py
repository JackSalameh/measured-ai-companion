"""WB2.4-b 1-D network versus the chapter 3 baseline, under the same held-out-size split.

Network: cnn.make (1,611 parameters) on standardized raw segments, Adam (lr 0.003), batch 32, 20 epochs.
Splits: chapter 3's held-out fault size (7, 14, 21, 28 mils), and for reference one random split of
segments (fold 1 of the stratified 5-fold split, seed 401).
Variants, each on all four held-out sizes:
  plain                    three initializations (seeds 411, 412, 413), to show the spread;
  weight decay             decoupled, 0.1 per unit learning rate (seed 411);
  dropout                  keep 0.5 before the output layer (seed 411);
  augmentation             each training segment shifted circularly by a random amount and scaled by a
                           random factor between 0.8 and 1.2, new draws every epoch (seed 411);
  early stopping           validation = 20% of the training segments (same bearings), patience 3 (seed 411).
Scores: balanced accuracy over segments per held-out size (a constant prediction scores 1/3, and 1/2 on
the 28-mil fold, which has two classes). The chapter 3 baselines are read from its saved output.
"""
import copy
import pathlib
import re
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import cnn  # noqa: E402
import wb2_3_b_split_audit as ch3  # noqa: E402
import data4  # noqa: E402
import nn  # noqa: E402

EPOCHS, BATCH, LR = 20, 32, 0.003
CH3 = pathlib.Path(__file__).resolve().parents[2] / "ch03" / "workbench" / "expected" / "wb2_3_b_split_audit.txt"


def augment(xb, g):
    out = np.empty_like(xb)
    for i in range(len(xb)):
        out[i] = np.roll(xb[i], g.index(xb.shape[2]), axis=-1) * g.uniform(0.8, 1.2)
    return out


def fit(Xtr, ytr, seed, keep=1.0, wd=0.0, aug=False, early=False):
    net = cnn.make(seed, keep)
    opt = nn.Adam(LR, wd=wd)
    g = nn.Rng(seed + 2000)
    if early:
        tr, va = nn.mlkit.stratified_kfold(ytr, 5, seed=seed + 3000)[0]
        hist = nn.train(net, opt, Xtr[tr], ytr[tr], EPOCHS, BATCH, g, Xtr[va], ytr[va], patience=3)
    else:
        hist = nn.train(net, opt, Xtr, ytr, EPOCHS, BATCH, g, augment=augment if aug else None)
    return net, hist


def baseline_rows():
    rows = {}
    for line in CH3.read_text().splitlines():
        for key, p in (("forest", "forest, all 13"), ("rule", "rule: largest")):
            if line.strip().startswith(p):
                rows[key] = [float(v) for v in re.findall(r"\d\.\d{3}", line)[:4]]
    return rows


def main():
    X, y, meta = data4.segments()
    folds = data4.size_folds(meta)
    t_all = time.time()
    print(f"WB2.4-b. 1-D network ({cnn.make(1).n_params()} parameters), Adam lr {LR}, batch {BATCH}, {EPOCHS} epochs")
    tr, va = nn.mlkit.stratified_kfold(y, 5, seed=401)[0]
    net, _ = fit(X[tr], y[tr], 411)
    print(f"  random split of segments (fold 1): balanced accuracy {data4.balanced(y[va], net.predict(X[va])):.3f}")
    print(f"\n  held-out fault size: balanced accuracy per fold")
    print(f"  {'model':34s} {'7 mils':>7s} {'14 mils':>8s} {'21 mils':>8s} {'28 mils':>8s} {'mean':>6s} {'epochs':>7s} {'time':>7s}")
    variants = [("network, plain, seed 411", dict(seed=411)), ("network, plain, seed 412", dict(seed=412)),
                ("network, plain, seed 413", dict(seed=413)), ("network, weight decay", dict(seed=411, wd=0.1)),
                ("network, dropout", dict(seed=411, keep=0.5)), ("network, augmentation", dict(seed=411, aug=True)),
                ("network, early stopping", dict(seed=411, early=True))]
    results, preds = {}, {}
    for name, kw in variants:
        t0, accs, eps = time.time(), [], []
        pred = np.empty(len(y), dtype=int)
        for d, tr, te in folds:
            net, hist = fit(X[tr], y[tr], **kw)
            pred[te] = net.predict(X[te])
            accs.append(data4.balanced(y[te], pred[te]))
            eps.append(len(hist))
        results[name], preds[name] = accs, pred
        ep = f"{min(eps)}-{max(eps)}" if min(eps) != max(eps) else str(eps[0])
        print(f"  {name:34s} " + " ".join(f"{a:8.3f}" for a in accs) + f" {np.mean(accs):6.3f} {ep:>7s} {time.time() - t0:6.0f}s")
    for key, label in (("forest", "chapter 3 forest, 13 features"), ("rule", "chapter 3 rule, no training")):
        a = baseline_rows()[key]
        print(f"  {label:34s} " + " ".join(f"{v:8.3f}" for v in a) + f" {np.mean(a):6.3f}")
    plain = np.array([results[f"network, plain, seed {s}"] for s in (411, 412, 413)])
    print(f"\n  spread over the three seeds: mean {plain.mean(1).min():.3f} to {plain.mean(1).max():.3f};"
          f" per fold, largest range {np.max(plain.max(0) - plain.min(0)):.3f}")
    files = meta[:, 0].astype(int)
    units = np.array([f"{l}{d}" for l, d in zip(meta[:, 1], meta[:, 2])])
    print("\n  held-out fault size, majority vote of the segments of each record (Wilson 95% intervals)")
    for name in variants:
        name = name[0]
        k, n = ch3.record_votes(files, y, preds[name])
        ku, nu = ch3.unit_votes(files, units, y, preds[name])
        lo, hi = ch3.wilson(k, n)
        lou, hiu = ch3.wilson(ku, nu)
        print(f"  {name:34s} records {k:2d} of {n} ({lo:.3f} to {hi:.3f});  bearings {ku:2d} of {nu} ({lou:.3f} to {hiu:.3f})")
    print(f"  total training time {time.time() - t_all:.0f} s on this machine (NumPy, one CPU core)")
    return results


if __name__ == "__main__":
    main()

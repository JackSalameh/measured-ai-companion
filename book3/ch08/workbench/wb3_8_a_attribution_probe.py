"""WB3.8-a: attribution and probes on the 1-D bearing network (Volume III, chapter 8).

The network of Volume II, chapter 4 is trained exactly as in chapter 7 (CWRU fault segments, 0 hp fit pool,
seed 711, 20 epochs). Part 1 checks integrated gradients for completeness; Part 2 runs the cascading
randomization sanity check; Part 3 tests faithfulness by deleting the most-attributed samples; Part 4 trains
linear probes on the network's 16 pooled features, with a control task.
Run: python wb3_8_a_attribution_probe.py (a few minutes; needs the CWRU files, MEASUREDAI_CWRU)."""
import numpy as np

import attr8 as A

S, E = A.S, A.E
NAMES = ("inner race", "ball", "outer race")


def mean_sd(v):
    return f"{np.mean(v):.3f} (SD {np.std(v, ddof=1):.3f})"


def main():
    X, y, files, dia, load, pos, n = S.table()
    fit, cal, test = S.pools(pos, n)
    Xs = E.standardized_segments([int(f) for f in dict.fromkeys(files.tolist())])
    tr = fit & (load == 0)
    net = E.train(Xs[tr], y[tr])
    g = np.random.default_rng(8102)
    pick = np.concatenate([g.choice(np.where(test & (load == 0) & (y == c))[0], 20, replace=False) for c in range(3)])
    Xp, yp = Xs[pick], y[pick]
    print(f"WB3.8-a: network trained at 0 hp (seed 711); {len(pick)} test segments at 0 hp, 20 per fault location; "
          f"target = the logit of the true class")
    pred = A.logits(net, Xp).argmax(1)
    print(f"  the network classifies {int((pred == yp).sum())} of {len(yp)} of them correctly")

    print("\nPart 1: completeness of integrated gradients (zero baseline = the mean of a standardized segment)")
    f0 = A.logits(net, np.zeros_like(Xp[:1]))[0]
    print("  baseline logits (inner race, ball, outer race): " + ", ".join(f"{v:.3f}" for v in f0))
    IG = {}
    for m in (16, 64, 256):
        IG[m] = A.integrated_gradients(net, Xp, yp, m=m)
        err = A.completeness_error(net, Xp, yp, IG[m])
        print(f"  m = {m:3d} steps: relative error |sum of attributions - (F(x) - F(0))| / |F(x) - F(0)|: "
              f"median {np.median(err):.4f}, largest {err.max():.4f}")
    ig = IG[64]

    print("\nPart 2: cascading randomization (Adebayo et al. 2018); mean Spearman correlation over the 60 segments")
    gx = A.grad(net, Xp, yp) * Xp
    gr = A.grad(net, Xp, yp)
    base = {"integrated gradients": np.abs(ig), "gradient x input": np.abs(gx), "gradient": np.abs(gr)}
    ax = np.abs(Xp).reshape(len(Xp), -1)
    signed = {"integrated gradients": ig, "gradient x input": gx, "gradient": gr}
    print(f"  {'network':<34}{'method':<22}{'vs trained map':>15}{'SD':>7}{'vs |input|':>12}{'signed vs trained':>19}")
    for stage in ("trained", "dense", "conv2", "conv1"):
        mnet = net if stage == "trained" else A.randomize(A.copy_net(net), stage)
        acc = (A.logits(mnet, Xp).argmax(1) == yp).mean()
        raw = {"integrated gradients": A.integrated_gradients(mnet, Xp, yp, m=64),
               "gradient x input": A.grad(mnet, Xp, yp) * Xp, "gradient": A.grad(mnet, Xp, yp)}
        maps = {k: np.abs(v) for k, v in raw.items()}
        label = {"trained": "trained", "dense": "dense layer random", "conv2": "dense + conv 2 random",
                 "conv1": "all layers random"}[stage]
        for meth, M in maps.items():
            r0 = [A.spearman(M[i].ravel(), base[meth][i].ravel()) for i in range(len(Xp))]
            rx = [A.spearman(M[i].ravel(), ax[i]) for i in range(len(Xp))]
            rs = [A.spearman(raw[meth][i].ravel(), signed[meth][i].ravel()) for i in range(len(Xp))]
            print(f"  {label + f' (acc {acc:.2f})':<34}{meth:<22}{np.mean(r0):15.3f}{np.std(r0, ddof=1):7.3f}"
                  f"{np.mean(rx):12.3f}{np.mean(rs):19.3f}")

    print("\nPart 3: deletion test. Set the q% most-attributed samples to 0 (the baseline) and re-score")
    idx = np.arange(len(Xp))
    F = A.logits(net, Xp)[idx, yp]
    print(f"  target logit before deletion: mean {F.mean():.3f}")
    print(f"  {'q':>4}{'by |IG|':>14}{'by |grad|':>14}{'by |x|':>14}{'random':>14}   accuracy after (IG, grad, |x|, random)")
    flat = Xp.reshape(len(Xp), -1)
    for q in (0.02, 0.05, 0.10, 0.20):
        k = int(round(q * flat.shape[1]))
        res = []
        for rank in ("ig", "grad", "x", "rand"):
            Z = flat.copy()
            for i in range(len(Z)):
                if rank == "ig":
                    sel = np.argsort(-np.abs(ig[i].ravel()))[:k]
                elif rank == "grad":
                    sel = np.argsort(-np.abs(gr[i].ravel()))[:k]
                elif rank == "x":
                    sel = np.argsort(-np.abs(flat[i]))[:k]
                else:
                    sel = g.choice(flat.shape[1], k, replace=False)
                Z[i, sel] = 0.0
            L = A.logits(net, Z.reshape(Xp.shape))
            res.append(((F - L[idx, yp]).mean(), (L.argmax(1) == yp).mean()))
        print(f"  {int(q * 100):3d}%" + "".join(f"{d:14.3f}" for d, _ in res) + "   " + ", ".join(f"{a:.2f}" for _, a in res))

    print("\nPart 4: linear probes on the 16 pooled features; train on the fit pool, test on the test pool (all loads)")
    H = A.hidden(net, Xs)
    Hr = A.hidden(A.cnn.make(8101), Xs)
    recs = np.unique(files)
    ctrl_of = dict(zip(recs, np.random.default_rng(8103).integers(0, 4, len(recs))))
    ctrl = np.array([ctrl_of[f] for f in files])
    tasks = (("fault location (3 classes)", y, 3), ("load (4 classes)", load, 4),
             ("control: random class per record (4)", ctrl, 4))
    print(f"  {'task':<40}{'majority':>9}{'trained net':>13}{'random net':>12}   (test accuracy; train accuracy in brackets)")
    acc = {}
    for name, lab, k in tasks:
        maj = np.mean(lab[test] == np.bincount(lab[fit]).argmax())
        row = []
        for key, HH in (("trained", H), ("random", Hr)):
            ptr, pte = A.logistic_probe(HH[fit], lab[fit], HH[test], k)
            acc[(name, key)] = (pte == lab[test]).mean()
            row.append(f"{acc[(name, key)]:.3f} [{(ptr == lab[fit]).mean():.3f}]")
        print(f"  {name:<40}{maj:9.3f}{row[0]:>17}{row[1]:>16}")
    for key in ("trained", "random"):
        sel = acc[("load (4 classes)", key)] - acc[("control: random class per record (4)", key)]
        print(f"  selectivity for load, {key} network (load accuracy minus control accuracy): {sel:.3f}")
    print("  ten control draws (seeds 8103-8112), trained network:")
    ca = []
    for sd in range(8103, 8113):
        co = dict(zip(recs, np.random.default_rng(sd).integers(0, 4, len(recs))))
        cl = np.array([co[f] for f in files])
        _, pte = A.logistic_probe(H[fit], cl[fit], H[test], 4)
        ca.append((pte == cl[test]).mean())
    la = acc[("load (4 classes)", "trained")]
    print(f"    control accuracy {min(ca):.3f} to {max(ca):.3f} (mean {np.mean(ca):.3f}); "
          f"selectivity for load {la - max(ca):.3f} to {la - min(ca):.3f}")


if __name__ == "__main__":
    main()

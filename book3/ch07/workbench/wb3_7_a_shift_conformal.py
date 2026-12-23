"""WB3.7-a Load shift, conformal sets, physics features and an edge-sized network (CWRU, Volume II data).

Part 1: forests trained at one motor load, tested at each load (balanced accuracy, 3 fault classes), on
generic features, on the three physics features (envelope ratios at the defect frequencies), and on all 13;
the no-training rule of Volume II; record-level majority votes for training at 0 hp.
Part 2: split conformal prediction sets (alpha 0.1) for the 13-feature forest, calibrated at the training
load, then applied at every load; and recalibrated with calibration segments of the test load.
Part 3: the physics part with a wrong shaft speed (each record's speed times a factor).
Part 4: the 1-D network of Volume II trained at 0 hp: size, operations, and 8-bit quantization.
Run: python wb3_7_a_shift_conformal.py (about two minutes; needs the CWRU files, MEASUREDAI_CWRU)."""
import numpy as np

import edge7 as E
import shift7 as S

ALPHA = 0.1


def main():
    X, y, files, dia, load, pos, n = S.table()
    fit, cal, test = S.pools(pos, n)
    print(f"Data: {len(y)} fault segments of {len(np.unique(files))} records (11 bearings x 4 loads); "
          f"per record {n.min()} to {n.max()} segments")
    print(f"  pools: fit {fit.sum()}, calibration {cal.sum()}, test {test.sum()} segments "
          f"(per load: fit {(fit & (load == 0)).sum()}, calibration {(cal & (load == 0)).sum()}, test {(test & (load == 0)).sum()})")

    print("\nPart 1: balanced accuracy, rows = training load (hp), columns = test load")
    sets = (("generic (10 features)", S.GENERIC), ("physics (3 envelope ratios)", S.PHYSICS), ("all 13", S.ALL))
    summ = {}
    for name, cols in sets:
        M = np.zeros((4, 4))
        for a in range(4):
            tr = fit & (load == a)
            for b in range(4):
                te = test & (load == b)
                M[a, b] = S.balanced(y[te], S.forest_scores(X[tr], y[tr], X[te], cols).argmax(1))
        off = M[~np.eye(4, dtype=bool)]
        summ[name] = (np.diag(M).mean(), off.mean(), off.min())
        print(f"  {name}")
        for a in range(4):
            print("   ", f"{a} hp:", "  ".join(f"{v:.3f}" for v in M[a]))
        print(f"    same load mean {np.diag(M).mean():.3f}; other loads mean {off.mean():.3f}, worst {off.min():.3f}")
        far = [M[a, b] for a in range(4) for b in range(4) if abs(a - b) == 3]
        near = [M[a, b] for a in range(4) for b in range(4) if abs(a - b) == 1]
        print(f"    load 1 hp apart: mean {np.mean(near):.3f}; 3 hp apart: mean {np.mean(far):.3f}")
    rule = [S.balanced(y[test & (load == b)], S.rule_scores(X[test & (load == b)]).argmax(1)) for b in range(4)]
    print("  rule, no training:", "  ".join(f"{v:.3f}" for v in rule), f"  mean {np.mean(rule):.3f}")
    print("  drop from same load to other loads (mean): " + "; ".join(f"{k} {v[0] - v[1]:.3f}" for k, v in summ.items()))
    tr = fit & (load == 0)
    for name, cols in sets:
        right, tot, per = 0, 0, {}
        for b in (1, 2, 3):
            te = test & (load == b)
            p = S.forest_scores(X[tr], y[tr], X[te], cols).argmax(1)
            for fl in np.unique(files[te]):
                s = files[te] == fl
                ok = int(np.argmax(np.bincount(p[s], minlength=3)) == y[te][s][0])
                right += ok
                tot += 1
                key = (int(y[te][s][0]), int(dia[te][s][0]))       # one bearing = fault location and diameter
                per.setdefault(key, []).append(ok)
        lo, hi = S.wilson(right, tot)
        g = np.random.default_rng(7209)
        units = np.array([sum(v) for v in per.values()]), np.array([len(v) for v in per.values()])
        boots = []
        for _ in range(4000):
            i = g.integers(0, len(per), len(per))
            boots.append(units[0][i].sum() / units[1][i].sum())
        blo, bhi = np.quantile(boots, [0.025, 0.975])
        print(f"  trained at 0 hp, {name}: records voted right at 1-3 hp: {right} of {tot} (Wilson 95% {lo:.3f} to {hi:.3f}); "
              f"bearings with all 3 right: {sum(min(v) for v in per.values())} of {len(per)}; "
              f"bootstrap over the {len(per)} bearings, 95% {blo:.3f} to {bhi:.3f}")

    print(f"\nPart 2: split conformal sets, 13-feature forest, alpha {ALPHA} (target coverage {1 - ALPHA:.1f})")
    for a in (0, 3):
        tr, ca = fit & (load == a), cal & (load == a)
        Pc = S.forest_scores(X[tr], y[tr], X[ca], S.ALL)
        q = S.conformal_threshold(Pc[np.arange(ca.sum()), y[ca]], ALPHA)
        k = int(np.ceil((ca.sum() + 1) * (1 - ALPHA)))
        print(f"  trained and calibrated at {a} hp: n = {ca.sum()}, rank {k}, threshold q = {q:.3f} (a class enters the set when p >= {1 - q:.3f})")
        qa = S.conformal_threshold(S.forest_scores(X[tr], y[tr], X[cal], S.ALL)[np.arange(cal.sum()), y[cal]], ALPHA)
        print(f"    calibrated on the calibration segments of all four loads instead: n = {cal.sum()}, q = {qa:.3f}")
        print(f"    {'test load':<10}{'accuracy':>9}{'coverage':>10}{'Wilson 95%':>16}{'mean size':>11}{'empty':>8}   recalibrated at the test load: coverage, size   all loads: coverage, size")
        for b in range(4):
            te = test & (load == b)
            P = S.forest_scores(X[tr], y[tr], X[te], S.ALL)
            C = S.conformal_sets(P, q)
            cov = C[np.arange(te.sum()), y[te]]
            lo, hi = S.wilson(int(cov.sum()), int(te.sum()))
            cb = cal & (load == b)
            qb = S.conformal_threshold(S.forest_scores(X[tr], y[tr], X[cb], S.ALL)[np.arange(cb.sum()), y[cb]], ALPHA)
            Cb = S.conformal_sets(P, qb)
            covb = Cb[np.arange(te.sum()), y[te]].mean()
            Ca = S.conformal_sets(P, qa)
            cova = Ca[np.arange(te.sum()), y[te]].mean()
            print(f"    {b} hp{'':<6}{S.balanced(y[te], P.argmax(1)):9.3f}{cov.mean():10.3f}   {lo:.3f} to {hi:.3f}"
                  f"{C.sum(1).mean():11.2f}{(C.sum(1) == 0).mean():8.3f}   {covb:.3f}, {Cb.sum(1).mean():.2f} (q {qb:.3f})"
                  f"   {cova:.3f}, {Ca.sum(1).mean():.2f}")

    print("\nPart 3: the physics part with a mismeasured shaft speed (each record's speed x factor)")
    tr = fit & (load == 0)
    print(f"  {'factor':<8}{'rule, mean over loads':>24}{'13-feature forest, mean over 1-3 hp':>38}")
    for fac in (0.90, 0.95, 0.97, 1.00, 1.03, 1.05, 1.10):
        Xw = X if fac == 1.0 else S.with_speed(X, files, fac)
        r = np.mean([S.balanced(y[test & (load == b)], S.rule_scores(Xw[test & (load == b)]).argmax(1)) for b in range(4)])
        f13 = np.mean([S.balanced(y[test & (load == b)], S.forest_scores(X[tr], y[tr], Xw[test & (load == b)], S.ALL).argmax(1)) for b in (1, 2, 3)])
        print(f"  {fac:<8.2f}{r:24.3f}{f13:38.3f}")
    bpfi = 5.4152 * 1730 / 60
    print(f"  bin width 12000/2048 = {12000 / 2048:.2f} Hz; BPFI at 1730 rpm {bpfi:.1f} Hz, a 5% speed error moves it {0.05 * bpfi:.1f} Hz")

    print("\nPart 4: the 1-D network of Volume II, trained at 0 hp on the fit pool (seed 711, 20 epochs)")
    Xs = E.standardized_segments([int(f) for f in dict.fromkeys(files.tolist())])
    tr = fit & (load == 0)
    net = E.train(Xs[tr], y[tr])
    qnet = E.quantized_copy(net)
    rng = E.act_ranges(net, Xs[tr])
    c1, c2, d = E.macs()
    l1, p1, l2, _ = E.cnn.shapes()
    live = max(2048 + 8 * l1, 8 * l1 + 8 * p1, 8 * p1 + 16 * l2)
    npar = net.n_params()
    nw = sum(layer.p["W"].size for layer in net.layers if "W" in getattr(layer, "p", {}))
    print(f"  parameters {npar:,} ({nw:,} weights, {npar - nw} biases); multiply-adds per segment: conv 1 {c1:,}, conv 2 {c2:,}, dense {d}, total {c1 + c2 + d:,}")
    print(f"  memory for parameters: float32 {4 * npar:,} bytes; int8 weights + int32 biases {nw + 4 * (npar - nw):,} bytes + 3 scales")
    print(f"  largest number of activations alive at once (input and conv 1 output): {live:,} values, "
          f"{live:,} bytes in int8, {4 * live:,} bytes in float32")
    print(f"  {'test load':<10}{'float32':>9}{'int8 weights':>14}{'int8 weights + activations':>28}{'changed predictions':>22}")
    for b in range(4):
        te = test & (load == b)
        pf, pq = net.predict(Xs[te]), qnet.predict(Xs[te])
        pqa = E.predict_qa(qnet, Xs[te], rng)
        print(f"  {b} hp{'':<6}{S.balanced(y[te], pf):9.3f}{S.balanced(y[te], pq):14.3f}{S.balanced(y[te], pqa):28.3f}"
              f"{np.mean(pf != pqa):22.3f}")
    np.savez(E.HERE / "out" / "net_load0.npz", **{f"{i}_{k}": layer.p[k] for i, layer in enumerate(net.layers) for k in getattr(layer, "p", {})})


if __name__ == "__main__":
    main()

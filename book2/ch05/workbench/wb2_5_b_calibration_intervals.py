"""WB2.5-b Calibration and intervals.

Part 1. Calibration of the chapter 4 network: reliability bins and expected calibration error (10 equal-width
        bins of confidence = the largest class probability) on seen bearings (random split, fold 1) and on
        unseen bearings (held-out sizes). Temperature scaling fitted three ways: on the seen-bearing
        validation segments; and, for each held-out size, on the held-out predictions of the other three sizes
        (cross-fitted). Accuracy does not change with the temperature; confidence does.
Part 2. Intervals for the network's balanced accuracy on unseen bearings (pooled over the four folds):
        percentile bootstrap resampling segments, and resampling bearings (the clustered units), 2,000
        resamples each, series generator seeds 501 and 502; bearing resamples that lack one of the three classes
        are skipped (also in part 4).
Part 3. The interval method checked against exact results on a small case: a proportion k of n = 11 units.
        Percentile bootstrap (computed exactly from the binomial distribution, i.e. with infinitely many
        resamples), Wilson and Clopper-Pearson intervals, and their exact coverage at several true values.
Part 4. Paired comparison of the network and chapter 3's rule on the same 44 records (majority vote): the
        discordant records with an exact McNemar test, the rule's own bearing interval (seed 504), and a paired
        bootstrap over bearings of the difference in balanced accuracy (2,000 resamples, seed 503).
"""
import numpy as np

import eval5 as ev
import scores5


def part1(sc):
    print("Part 1. Calibration (confidence = largest class probability; 10 equal-width bins)")
    zr, yr, z, y, meta = sc["Zr"], sc["yr"], sc["Z"], sc["y"], sc["meta"]
    dia = meta[:, 2].astype(int)
    res = {}
    for name, zz, yy in (("seen bearings (random split, fold 1)", zr, yr), ("unseen bearings (held-out sizes)", z, y)):
        p = ev.softmax(zz)
        conf, correct = p.max(1), (p.argmax(1) == yy)
        print(f"  {name}: {len(yy)} segments, accuracy {correct.mean():.3f}, mean confidence {conf.mean():.3f}, "
              f"ECE {ev.ece(conf, correct):.3f}, NLL {ev.nll(zz, yy):.3f}")
        rows = ev.reliability(conf, correct)
        print("    bin upper edge  " + " ".join(f"{(m + 1) / 10:5.1f}" for m in range(10)))
        print("    segments        " + " ".join(f"{c:5d}" for c, _, _ in rows))
        print("    mean confidence " + " ".join(f"{m:5.3f}" if c else "    -" for c, m, _ in rows))
        print("    accuracy        " + " ".join(f"{a:5.3f}" if c else "    -" for c, _, a in rows))
        res[name] = (conf, correct)
    T_seen = ev.fit_temperature(zr, yr)
    p = ev.softmax(z, T_seen)
    conf, correct = p.max(1), p.argmax(1) == y
    print(f"\n  temperature fitted on seen-bearing validation: T = {T_seen:.3f}; on unseen bearings: "
          f"accuracy {correct.mean():.3f}, mean confidence {conf.mean():.3f}, ECE {ev.ece(conf, correct):.3f}, NLL {ev.nll(z, y, T_seen):.3f}")
    print("  (the search interval for T is 0.01 to 100; a value at an end means the likelihood kept improving toward it)")
    conf2, correct2, Ts = np.empty(len(y)), np.empty(len(y), bool), []
    nll_sum = 0.0
    for d in (7, 14, 21, 28):
        te, other = dia == d, dia != d
        T = ev.fit_temperature(z[other], y[other])
        Ts.append(T)
        p = ev.softmax(z[te], T)
        conf2[te], correct2[te] = p.max(1), p.argmax(1) == y[te]
        nll_sum += ev.nll(z[te], y[te], T) * te.sum()
    print(f"  temperature cross-fitted on the other held-out sizes: T = " + ", ".join(f"{t:.2f}" for t in Ts) +
          f" (for 7, 14, 21, 28 mils); accuracy {correct2.mean():.3f}, mean confidence {conf2.mean():.3f}, "
          f"ECE {ev.ece(conf2, correct2):.3f}, NLL {nll_sum / len(y):.3f}")
    res["T_seen"], res["Ts"] = T_seen, Ts
    return res


def units_of(meta):
    return np.array([f"{l}{d}" for l, d in zip(meta[:, 1], meta[:, 2])])


def part2(sc):
    z, y, meta = sc["Z"], sc["y"], sc["meta"]
    p = ev.softmax(z).argmax(1)
    est = ev.balanced(y, p)
    print(f"\nPart 2. Balanced accuracy of the network on unseen bearings, pooled: {est:.3f}")
    seg = ev.bootstrap(lambda i: ev.balanced(y[i], p[i]), len(y), 2000, 501)
    units = units_of(meta)
    names = sorted(set(units.tolist()))
    members = [np.flatnonzero(units == u) for u in names]

    def by_unit(ix):
        idx = np.concatenate([members[j] for j in ix])
        return ev.balanced(y[idx], p[idx]) if len(np.unique(y[idx])) == 3 else np.nan
    clu = ev.bootstrap(by_unit, len(names), 2000, 502)
    clu = clu[~np.isnan(clu)]
    for name, reps, n in (("resampling segments", seg, len(y)), ("resampling bearings", clu, len(names))):
        lo, hi = ev.percentile(reps)
        print(f"  {name:20s} ({n:4d} units): 95% percentile interval {lo:.3f} to {hi:.3f} (width {hi - lo:.3f}; {len(reps)} usable resamples)")
    return est, seg, clu


def part3():
    print("\nPart 3. A proportion of k out of n = 11 units: three 95% intervals and their exact coverage")
    for k in (9, 6):
        b, w, c = ev.boot_binomial_exact(k, 11), ev.wilson(k, 11), ev.clopper_pearson(k, 11)
        print(f"  k = {k:2d}: percentile bootstrap {b[0]:.3f} to {b[1]:.3f}; Wilson {w[0]:.3f} to {w[1]:.3f}; "
              f"Clopper-Pearson {c[0]:.3f} to {c[1]:.3f}")
    ps = (0.5, 0.7, 0.8, 0.9, 0.95)
    print("  true proportion        " + " ".join(f"{p:6.2f}" for p in ps))
    for name, m in (("percentile bootstrap", ev.boot_binomial_exact), ("Wilson", ev.wilson), ("Clopper-Pearson", ev.clopper_pearson)):
        print(f"  {name:22s} " + " ".join(f"{ev.coverage(m, 11, p):6.3f}" for p in ps))


def part4(sc):
    z, y, meta, env = sc["Z"], sc["y"], sc["meta"], sc["env"]
    pn, pr = ev.softmax(z).argmax(1), env.argmax(1)
    files = meta[:, 0].astype(int)
    recs = sorted(set(files.tolist()))
    right_n, right_r = [], []
    for f in recs:
        s = files == f
        right_n.append(np.argmax(np.bincount(pn[s], minlength=3)) == y[s][0])
        right_r.append(np.argmax(np.bincount(pr[s], minlength=3)) == y[s][0])
    right_n, right_r = np.array(right_n), np.array(right_r)
    b, c = int(np.sum(right_n & ~right_r)), int(np.sum(~right_n & right_r))
    print(f"\nPart 4. Network and rule on the same {len(recs)} records (majority vote)")
    print(f"  both right {int(np.sum(right_n & right_r))}, both wrong {int(np.sum(~right_n & ~right_r))}, "
          f"only the network right {b}, only the rule right {c}; exact McNemar p = {ev.mcnemar_exact(b, c):.4f}")
    units = units_of(meta)
    names = sorted(set(units.tolist()))
    members = [np.flatnonzero(units == u) for u in names]

    def diff(ix):
        idx = np.concatenate([members[j] for j in ix])
        if len(np.unique(y[idx])) < 3:
            return np.nan
        return ev.balanced(y[idx], pr[idx]) - ev.balanced(y[idx], pn[idx])
    def rule_only(ix):
        idx = np.concatenate([members[j] for j in ix])
        return ev.balanced(y[idx], pr[idx]) if len(np.unique(y[idx])) == 3 else np.nan
    rr = ev.bootstrap(rule_only, len(names), 2000, 504)
    rr = rr[~np.isnan(rr)]
    lo, hi = ev.percentile(rr)
    print(f"  pooled balanced accuracy: network {ev.balanced(y, pn):.3f}, rule {ev.balanced(y, pr):.3f}; "
          f"rule alone, bootstrap over bearings (seed 504) 95% {lo:.3f} to {hi:.3f} (width {hi - lo:.3f})")
    est = ev.balanced(y, pr) - ev.balanced(y, pn)
    reps = ev.bootstrap(diff, len(names), 2000, 503)
    reps = reps[~np.isnan(reps)]
    lo, hi = ev.percentile(reps)
    print(f"  balanced accuracy, rule minus network: {est:.3f}; paired bootstrap over bearings 95% {lo:.3f} to {hi:.3f} "
          f"({len(reps)} usable resamples; share of resamples at or below 0: {np.mean(reps <= 0):.3f})")


if __name__ == "__main__":
    print("WB2.5-b. Calibration and intervals")
    sc = scores5.scores()
    part1(sc)
    part2(sc)
    part3()
    part4(sc)

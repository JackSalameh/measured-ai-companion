"""WB2.5-a Curves and areas: ROC and precision-recall curves from scores, checked against a direct count.

Part 1. A hand example of 8 cases (4 positive), as in the chapter text.
Part 2. The question "is this segment an inner-race fault?" on the 2,595 CWRU fault segments, each scored by a
        diagnoser that never saw its bearing: the chapter 4 network's probability of the inner-race class
        (trained without the segment's fault size) and chapter 3's envelope ratio at BPFI (no training).
        For both: ROC area by the trapezoid rule and by direct count of positive-negative pairs, average
        precision, and the precision expected at lower prevalences of inner-race faults (Bayes' rule).
Part 3. Intervals over bearings: the 11 bearings resampled with replacement (2,000 resamples, series generator
        seed 505; resamples without both an inner-race and another bearing are skipped), the two ROC areas and their
        difference computed on the same resamples.
"""
import numpy as np

import eval5 as ev
import scores5


def part1():
    y = np.array([1, 1, 0, 1, 0, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.55, 0.4, 0.3, 0.2])
    f, t, thr = ev.roc_points(y, s)
    r, p = ev.pr_points(y, s)
    print("Part 1. Hand example: scores 0.9 0.8 0.7 0.6 0.55 0.4 0.3 0.2, labels 1 1 0 1 0 0 1 0")
    print("  threshold  " + " ".join(f"{x:5.2f}" for x in thr[1:]))
    print("  TPR        " + " ".join(f"{x:5.2f}" for x in t[1:]))
    print("  FPR        " + " ".join(f"{x:5.2f}" for x in f[1:]))
    print("  recall     " + " ".join(f"{x:5.2f}" for x in r))
    print("  precision  " + " ".join(f"{x:5.2f}" for x in p))
    print(f"  ROC area: trapezoid {ev.auc_trapezoid(f, t):.4f}, pair count {ev.auc_rank(y, s):.4f}; "
          f"average precision {ev.average_precision(y, s):.4f}")
    return dict(auc=ev.auc_rank(y, s), ap=ev.average_precision(y, s))


def part2():
    sc = scores5.scores()
    y = (sc["y"] == 0).astype(int)                        # class 0 = inner race
    pnet = ev.softmax(sc["Z"])[:, 0]
    env = sc["env"][:, 0]                                  # envelope ratio at BPFI
    print(f"\nPart 2. Inner race against the rest, {len(y)} segments of unseen bearings "
          f"({y.sum()} inner race, prevalence {y.mean():.3f})")
    out = {}
    for name, s in (("network P(inner race)", pnet), ("envelope ratio at BPFI", env)):
        f, t, thr = ev.roc_points(y, s)
        a1, a2 = ev.auc_trapezoid(f, t), ev.auc_rank(y, s)
        ap = ev.average_precision(y, s)
        print(f"  {name:24s} ROC area: trapezoid {a1:.4f}, pair count {a2:.4f}, |difference| {abs(a1 - a2):.1e}; "
              f"average precision {ap:.3f}")
        out[name] = (f, t, thr, a2, ap)
    print("\n  operating point: the threshold with the largest TPR at FPR of 0.05 or less; precision at other prevalences")
    print(f"  {'score':24s} {'TPR':>6s} {'FPR':>6s}   precision at prevalence {y.mean():.3f}  0.10   0.01")
    for name, (f, t, thr, a, ap) in out.items():
        i = int(np.flatnonzero(f <= 0.05)[-1])
        pr = [ev.precision_at_prevalence(t[i], f[i], pi) for pi in (y.mean(), 0.10, 0.01)]
        print(f"  {name:24s} {t[i]:6.3f} {f[i]:6.3f}   {pr[0]:28.3f} {pr[1]:6.3f} {pr[2]:6.3f}")
    return out


def part3():
    sc = scores5.scores()
    y = (sc["y"] == 0).astype(int)
    pnet, env = ev.softmax(sc["Z"])[:, 0], sc["env"][:, 0]
    units = np.array([f"{l}{d}" for l, d in zip(sc["meta"][:, 1], sc["meta"][:, 2])])
    names = sorted(set(units.tolist()))
    members = [np.flatnonzero(units == u) for u in names]
    g = ev.Rng(505)
    reps = []
    for _ in range(2000):
        idx = np.concatenate([members[g.index(len(names))] for _ in range(len(names))])
        if 0 < y[idx].sum() < len(idx):
            a, b = ev.auc_rank(y[idx], pnet[idx]), ev.auc_rank(y[idx], env[idx])
            reps.append((a, b, b - a))
    reps = np.array(reps)
    print(f"\nPart 3. ROC areas with 95% percentile intervals over bearings ({len(reps)} usable resamples of 2,000)")
    for j, name in enumerate(("network P(inner race)", "envelope ratio at BPFI", "envelope minus network")):
        lo, hi = ev.percentile(np.sort(reps[:, j]))
        print(f"  {name:24s} {lo:.3f} to {hi:.3f}")
    print(f"  share of resamples where the envelope's area is not larger: {np.mean(reps[:, 2] <= 0):.3f}")


if __name__ == "__main__":
    print("WB2.5-a. Curves and areas")
    part1()
    part2()
    part3()

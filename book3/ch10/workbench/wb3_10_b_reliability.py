"""WB3.10-b Reliability calculator (chapter 10, Volume III).

Part 1  a chain of n steps, each right with probability p: p^n, formula against simulation.
Part 2  one step with a verifier (catches a wrong result with probability d, rejects a right one with probability f)
        and up to r retries: accepted-right, accepted-wrong and escalated, formula against simulation; then chains.
Part 3  the independence assumption on real data: chapter 5's recorded samples (60 arithmetic problems, 8 samples
        each, Qwen2.5-0.5B) with chapter 5's step verifier. Retry until the verifier accepts, in recorded order, and
        compare with the formula fed the pooled p, d and f.
Part 4  repeated runs: pass@k against pass^k (Yao et al. 2024) on the same samples.
Seeds 10001 onward. Run: python wb3_10_b_reliability.py (a few seconds)."""
import csv
import math
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
CH5 = HERE.parents[1] / "ch05" / "workbench" / "expected" / "samples5.csv"


def wilson(k, n, z=1.959963984540054):
    ph = k / n
    den = 1 + z * z / n
    mid = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return mid - h, mid + h


def chain(p, n):
    return p ** n


def step(p, d, f, r):
    """One step with a verifier and up to r retries (r + 1 attempts), attempts independent.
    Returns (accepted right, accepted wrong, escalated, expected attempts)."""
    rho = p * f + (1 - p) * d                    # probability an attempt is rejected
    geo = (1 - rho ** (r + 1)) / (1 - rho) if rho < 1 else r + 1
    return p * (1 - f) * geo, (1 - p) * (1 - d) * geo, rho ** (r + 1), geo


def sim_step(p, d, f, r, runs, rng):
    right = wrong = esc = 0
    att = 0
    for _ in range(runs):
        for i in range(r + 1):
            att += 1
            ok = rng.random() < p
            rejected = rng.random() < (f if ok else d)
            if not rejected:
                right += ok
                wrong += not ok
                break
        else:
            esc += 1
    return right / runs, wrong / runs, esc / runs, att / runs


def main():
    rng = np.random.default_rng(10001)
    print("WB3.10-b  Reliability calculator")
    print("\nPart 1. A chain of n independent steps, each right with probability p (simulation: 200,000 chains)")
    print(f"  {'p':>6}" + "".join(f"{'n=' + str(n):>16}" for n in (1, 3, 5, 10, 20)))
    gap = 0.0
    for p in (0.99, 0.95, 0.90, 0.80):
        cells = []
        for n in (1, 3, 5, 10, 20):
            s = (rng.random((200_000, n)) < p).all(1).mean()
            gap = max(gap, abs(s - chain(p, n)))
            cells.append(f"{chain(p, n):.3f} ({s:.3f})")
        print(f"  {p:>6.2f}" + "".join(f"{c:>16}" for c in cells))
    print(f"  formula (simulation in brackets); largest gap {gap:.4f}")
    for target in (0.9, 0.99):
        for n in (5, 10, 20):
            print(f"  for a {n}-step chain to succeed {target:.0%} of the time, each step needs p >= {target ** (1 / n):.4f}")

    print("\nPart 2. One step with a verifier and retries, formula against simulation (200,000 runs)")
    print(f"  {'p':>5}{'d':>6}{'f':>6}{'r':>3}{'right':>16}{'wrong':>16}{'escalated':>16}{'attempts':>10}")
    worst = 0.0
    for p, d, f, r in ((0.9, 0.0, 0.0, 0), (0.9, 0.9, 0.05, 0), (0.9, 0.9, 0.05, 2), (0.7, 0.9, 0.05, 2),
                       (0.7, 0.5, 0.05, 2), (0.7, 0.99, 0.2, 3)):
        fr = step(p, d, f, r)
        sm = sim_step(p, d, f, r, 200_000, rng)
        worst = max(worst, max(abs(a - b) for a, b in zip(fr[:3], sm[:3])))
        print(f"  {p:>5.2f}{d:>6.2f}{f:>6.2f}{r:>3}" + "".join(f"{a:>8.4f} ({b:.4f})" for a, b in zip(fr[:3], sm[:3]))
              + f"{fr[3]:>10.3f}")
    print(f"  largest gap {worst:.4f}")
    n = 5
    print(f"  a {n}-step chain, p = 0.9 per step:")
    for d, f, r in ((0.0, 0.0, 0), (0.9, 0.05, 0), (0.9, 0.05, 2), (0.5, 0.05, 2)):
        a, w, e, _ = step(0.9, d, f, r)
        print(f"    verifier d = {d:.2f}, f = {f:.2f}, {r} retries: whole chain right {a ** n:.3f}; at least one step "
              f"accepted wrong {1 - (1 - w) ** n:.3f}; at least one escalation {1 - (1 - e) ** n:.3f}")

    print("\nPart 3. The independence assumption on recorded data (chapter 5: 60 problems x 8 samples, step verifier)")
    rows = list(csv.DictReader(open(CH5, encoding="utf-8")))
    by = {}
    for x in rows:
        by.setdefault(int(x["pid"]), []).append((int(x["j"]), x["answer"] == x["truth"], x["verified"] == "1"))
    for k in by:
        by[k].sort()
    ok = np.array([o for v in by.values() for _, o, _ in v])
    ver = np.array([a for v in by.values() for _, _, a in v])
    p, d, f = ok.mean(), (~ver[~ok]).mean(), (~ver[ok]).mean()
    print(f"  pooled: p = {p:.4f} ({ok.sum()} of {len(ok)} samples right), d = {d:.4f} (wrong samples rejected), "
          f"f = {f:.4f} (right samples rejected)")
    print(f"  {'retries r':>10}{'right: data':>13}{'formula':>9}{'wrong: data':>13}{'formula':>9}{'escalated: data':>17}{'formula':>9}")
    res3 = {}
    for r in (0, 1, 3, 7):
        right = wrong = esc = 0
        for v in by.values():
            for _, o, a in v[: r + 1]:
                if a:
                    right += o
                    wrong += not o
                    break
            else:
                esc += 1
        P = len(by)
        fr = step(p, d, f, r)
        res3[r] = (right / P, wrong / P, esc / P) + fr[:3]
        lo, hi = wilson(right, P)
        print(f"  {r:>10}{right / P:>13.3f}{fr[0]:>9.3f}{wrong / P:>13.3f}{fr[1]:>9.3f}{esc / P:>17.3f}{fr[2]:>9.3f}"
              f"   right {right}/{P}, Wilson {lo:.3f} to {hi:.3f}")
    het = {}
    for r in (0, 1, 3, 7):
        tot = 0.0
        for v in by.values():
            o = np.array([x[1] for x in v])
            a_ = np.array([x[2] for x in v])
            pi = o.mean()
            di = (~a_[~o]).mean() if (~o).any() else 0.0
            fi = (~a_[o]).mean() if o.any() else 0.0
            tot += step(pi, di, fi, r)[0]
        het[r] = tot / len(by)
    print("  formula applied to each problem with its own p, d, f, then averaged (accepted right): "
          + ", ".join(f"r = {r}: {het[r]:.3f}" for r in het))
    ans = [(o, a) for v in by.values() for _, o, a in v]
    wrong_ans = [x for x in rows if x["answer"] != "" and x["answer"] != x["truth"]]
    rej = sum(x["verified"] == "0" for x in wrong_ans)
    print(f"  of the {len(wrong_ans)} wrong samples that state an answer, the verifier rejected {rej} "
          f"({rej / len(wrong_ans):.3f}); samples with no answer are always rejected")
    per = np.array([np.mean([o for _, o, _ in v]) for v in by.values()])
    print(f"  per-problem success rates: {np.sum(per == 0)} problems never right, {np.sum(per == 1)} always right, "
          f"{np.sum((per > 0) & (per < 1))} in between")

    print("\nPart 4. Repeated runs on the same samples: pass@k (at least one of k right) and pass^k (all k right),"
          " unbiased estimators over 8 samples per problem")
    nS = 8
    c = np.array([sum(o for _, o, _ in v) for v in by.values()])
    print(f"  {'k':>3}{'pass@k':>9}{'pass^k':>9}{'p^k (independent)':>20}")
    print(f"  problems right on all 8 samples: {int(np.sum(c == 8))}")
    for k in (1, 2, 4, 8):
        at = np.mean([1 - math.comb(nS - ci, k) / math.comb(nS, k) for ci in c])
        hat = np.mean([math.comb(ci, k) / math.comb(nS, k) for ci in c])
        print(f"  {k:>3}{at:>9.4f}{hat:>9.4f}{p ** k:>20.4f}")


if __name__ == "__main__":
    main()

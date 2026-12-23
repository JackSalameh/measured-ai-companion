"""WB3.5-a Voting and pass@k.

Part 1: exact accuracy of majority voting over n independent samples when each sample is right with
probability p, for two answers (right or wrong), and with the wrong answers spread over several values.
Part 2: the same average single-sample accuracy, 0.6, with errors that are correlated through question
difficulty: every question has its own p, and only the samples of one question are independent.
Part 3: the unbiased pass@k estimator of Chen et al. (2021), 1 - C(n-c, k)/C(n, k), against the plug-in
estimate 1 - (1 - c/n)^k, on 2,000 simulated problems with known p (seed 5201), n = 10 samples each.
Run: python wb3_5_a_voting.py (a few seconds)."""
import math
import pathlib
import sys
from itertools import product

import numpy as np

DATA = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "workbench" / "data").is_dir()) / "workbench" / "data"
sys.path.insert(0, str(DATA))
from rng import Rng  # noqa: E402


def maj_binary(p, n):
    """P(strict majority right) for odd n, two answers."""
    return sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n // 2 + 1, n + 1))


def plurality(p, n, w):
    """P(the right answer has strictly the most votes) when each sample is right with probability p and
    otherwise picks one of w wrong answers at random; ties count as failures. Exact by enumeration."""
    probs = [p] + [(1 - p) / w] * w
    total = 0.0

    def rec(i, left, counts, pr):
        nonlocal total
        if i == len(probs) - 1:
            counts = counts + [left]
            pr *= probs[i] ** left
            if counts[0] > max(counts[1:]):
                total += pr
            return
        for k in range(left + 1):
            rec(i + 1, left - k, counts + [k], pr * math.comb(left, k) * probs[i] ** k)
    rec(0, n, [], 1.0)
    return total


def pass_unbiased(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - math.prod(1.0 - k / i for i in range(n - c + 1, n + 1))


print("Part 1. Majority voting with independent samples")
print("  n    two answers p=0.6   two answers p=0.4   p=0.4, wrong answers spread over 4 values")
for n in (1, 3, 5, 9, 15, 25):
    print(f"{n:>3}   {maj_binary(0.6, n):>17.4f}   {maj_binary(0.4, n):>17.4f}   {plurality(0.4, n, 4):>17.4f}")

print("\nPart 2. The same mean accuracy 0.6 with correlated errors (two answers)")
mixes = {"A: all p = 0.6": [(1.0, 0.6)],
         "B: half 0.9, half 0.3": [(0.5, 0.9), (0.5, 0.3)],
         "C: 60% p = 1, 40% p = 0": [(0.6, 1.0), (0.4, 0.0)]}
print("  n    " + "   ".join(f"{k:>28}" for k in mixes))
for n in (1, 3, 5, 9, 15, 25):
    row = [sum(w * maj_binary(p, n) for w, p in mx) for mx in mixes.values()]
    print(f"{n:>3}    " + "   ".join(f"{x:>28.4f}" for x in row))
lim = [sum(w * (1.0 if p > 0.5 else 0.0 if p < 0.5 else 0.5) for w, p in mx) for mx in mixes.values()]
print("limit  " + "   ".join(f"{x:>28.4f}" for x in lim))

print("\nPart 3. pass@k: unbiased estimator against the plug-in estimate (2,000 problems, n = 10)")
g = Rng(5201)
N, NS = 2000, 10
ps = np.array([g.uniform() ** 2 for _ in range(N)])          # many hard problems, a few easy ones
cs = np.array([sum(1 for _ in range(NS) if g.uniform() < p) for p in ps])
print("  k    true pass@k   unbiased estimate   plug-in 1-(1-c/n)^k")
for k in (1, 2, 5, 10):
    true = np.mean(1 - (1 - ps) ** k)
    unb = np.mean([pass_unbiased(NS, c, k) for c in cs])
    plug = np.mean(1 - (1 - cs / NS) ** k)
    print(f"{k:>3}   {true:>11.4f}   {unb:>17.4f}   {plug:>19.4f}")
# exactness check: the estimator's expectation over c ~ Binomial(n, p) equals 1 - (1-p)^k
worst = max(abs(sum(math.comb(NS, c) * p ** c * (1 - p) ** (NS - c) * pass_unbiased(NS, c, k) for c in range(NS + 1))
                - (1 - (1 - p) ** k)) for p in (0.05, 0.3, 0.7) for k in (1, 3, 10))
print(f"expectation of the unbiased estimator minus 1 - (1-p)^k, exact sums over c, largest gap: {worst:.1e}")

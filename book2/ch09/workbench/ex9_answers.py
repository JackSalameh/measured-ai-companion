"""ex9_answers: the numbers in the answers to chapter 9's problems and stretch exercise."""
import math

from scipy import stats


def breakeven(w, r):
    k = 1 + (w - 1) / (1 - r)
    return k, math.floor(k) + 1


def clopper_pearson(x, n, level=0.95):
    a = (1 - level) / 2
    lo = 0.0 if x == 0 else stats.beta.ppf(a, x, n - x + 1)
    hi = 1.0 if x == n else stats.beta.ppf(1 - a, x + 1, n - x)
    return lo, hi


def main():
    print("ex9_answers  Chapter 9 problems")
    left = 8192 - 600 - 5 * 350 - 150 - 1000
    docs = (left - 2000) // 180
    print(f"P1 left for history and retrieval {left}; after 2,000 of history {left - 2000}; documents of 180 tokens: {docs}")
    first, fixed, n = 41, 12, 60
    print(f"P2 valid {first}/{n} = {100 * first / n:.1f}% -> {first + fixed}/{n} = {100 * (first + fixed) / n:.1f}%;"
          f" calls {n + (n - first)} ({100 * (n - first) / n:.1f}% more than {n})")
    for x in (2, 4):
        lo, hi = clopper_pearson(x, 4)
        print(f"P4 {x}/4: 95% exact interval {lo:.3f} to {hi:.3f}")
    p = stats.fisher_exact([[2, 2], [4, 0]])[1]
    print(f"P4 Fisher exact test, 2/4 vs 4/4: two-sided p = {p:.3f}")
    for w in (2.0, 1.25):
        k, first_k = breakeven(w, 0.1)
        print(f"P5 w = {w}, r = 0.1: caching pays if k > {k:.3f}, so from {first_k} requests")
    k, _ = breakeven(1.25, 0.05)
    print(f"Stretch: one write per group of n = ceil(T/delta) requests; pays if n > {k:.4f}, i.e. n >= 2, i.e. delta < T")


if __name__ == "__main__":
    main()

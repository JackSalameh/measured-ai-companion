"""Lab answer, WB3.12-a: how large must an evaluation of the P1 rules be for a 95% interval of +/- 5 points, if
tickets are independent, and if they come in templates as the P1 tickets do? The clustered answer is checked by
resampling templates."""
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evalstats12 as es  # noqa: E402
import wb3_12_a_stats as A  # noqa: E402

SEED = 2123


def main():
    texts, y, groups = A.p1.load()
    s = np.array([float(A.p1.Rules().predict(t) == q) for t, q in zip(texts, y)])
    p, n, k = s.mean(), len(s), len(np.unique(groups))
    half, zz = 0.05, es.z(0.025)
    n_naive = math.ceil(zz ** 2 * p * (1 - p) / half ** 2)
    cse = es.clustered_se(s, groups)
    k_need = math.ceil(k * (zz * cse / half) ** 2)
    per = n / k
    print(f"P1 rules: accuracy {p:.4f} on {n} tickets in {k} templates ({per:.1f} tickets per template)")
    print(f"  independent tickets: n = z^2 p(1-p) / 0.05^2 = {n_naive} tickets")
    print(f"  clustered: SE with {k} templates {cse:.4f}; SE scales as 1/sqrt(templates), so templates needed "
          f"= {k} x (1.96 x {cse:.4f} / 0.05)^2 = {k_need} (about {round(k_need * per):,} tickets)")
    rng = np.random.default_rng(SEED)
    ids = np.unique(groups)
    sums = np.array([s[groups == c].sum() for c in ids])
    sizes = np.array([(groups == c).sum() for c in ids])
    for kk in (32, 100, k_need):
        pick = rng.integers(0, k, size=(20000, kk))
        means = sums[pick].sum(1) / sizes[pick].sum(1)
        print(f"  resampling {kk:3d} templates (20,000 times): SE {means.std(ddof=1):.4f}, "
              f"95% half-width {zz * means.std(ddof=1):.4f}")
    return n_naive, k_need


if __name__ == "__main__":
    main()

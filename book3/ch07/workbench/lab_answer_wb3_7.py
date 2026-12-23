"""Lab answer, chapter 7 (Volume III): how many labeled segments from the new load does recalibration need?

The forest of WB3.7-a Part 2 is trained at 0 hp and used at 3 hp. Its conformal threshold is recalibrated
on m labeled segments drawn at random from the 3 hp calibration pool (m = 5, 10, 20, 50, 110), 500 draws
each; the sets are scored on the 3 hp test pool. alpha = 0.1. Needs the CWRU files (MEASUREDAI_CWRU)."""
import math

import numpy as np

import shift7 as S

ALPHA, LOAD, DRAWS = 0.1, 3, 500


def main():
    X, y, files, dia, load, pos, n = S.table()
    fit, cal, test = S.pools(pos, n)
    tr = fit & (load == 0)
    ca, te = cal & (load == LOAD), test & (load == LOAD)
    Pc = S.forest_scores(X[tr], y[tr], X[ca], S.ALL)
    Pt = S.forest_scores(X[tr], y[tr], X[te], S.ALL)
    sc = 1 - Pc[np.arange(ca.sum()), y[ca]]
    g = np.random.default_rng(7208)
    print(f"Lab WB3.7: forest trained at 0 hp, used at {LOAD} hp; recalibrated on m labeled {LOAD} hp segments "
          f"(pool of {ca.sum()}), {DRAWS} random draws, alpha {ALPHA}")
    print(f"  {'m':>4}{'rank':>6}{'mean coverage':>15}{'5th pct':>9}{'mean set size':>15}{'draws with q = inf':>20}")
    for m in (5, 10, 20, 50, 110):
        k = math.ceil((m + 1) * (1 - ALPHA))
        cov, size, inf = [], [], 0
        for _ in range(DRAWS if m < ca.sum() else 1):
            idx = g.choice(ca.sum(), m, replace=False)
            q = S.conformal_threshold(1 - sc[idx], ALPHA)
            inf += math.isinf(q)
            C = S.conformal_sets(Pt, q)
            cov.append(C[np.arange(te.sum()), y[te]].mean())
            size.append(C.sum(1).mean())
        print(f"  {m:4d}{k:6d}{np.mean(cov):15.3f}{np.quantile(cov, 0.05):9.3f}{np.mean(size):15.2f}{inf:20d}")


if __name__ == "__main__":
    main()

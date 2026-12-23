"""WB3.1-a Scaling sweep: train 25 toy models (5 sizes x 5 data amounts), measure their exact loss
against the true source, fit L(N, D) = E + A/N^alpha + B/D^beta, and compare the fitted floor E with
the true irreducible loss, which this toy world lets us compute."""
import numpy as np

import scalekit as sk

RANKS = (2, 4, 8, 16, 32)
DATA = (2 ** 16, 2 ** 18, 2 ** 20, 2 ** 22, 2 ** 24)
VAL = 2 ** 18           # one fixed validation set for early stopping, as in Kaplan et al. sec 4

pi, P = sk.make_source()
floor = sk.entropy_floor(pi, P)
print("Part 1. The toy world")
print(f"contexts {sk.K}, vocabulary {sk.V}, Zipf exponent {sk.ZIPF_S}")
print(f"true irreducible loss (entropy floor) {floor:.4f} nats; uniform guessing {np.log(sk.V):.4f} nats")

g = sk.Rng(3102)
va = sk.sample_counts(pi, P, VAL, g)
rows = []
for D in DATA:
    tr = sk.sample_counts(pi, P, D, g)
    seen = int((tr.sum(axis=1) > 0).sum())
    for r in RANKS:
        Q = sk.train(tr, va, r, g)
        rows.append((sk.n_params(r), D, sk.expected_loss(pi, P, Q), seen))

print("\nPart 2. Loss of each model (nats, exact expected loss against the source)")
print("params N  " + "".join(f"D={D:>9,}" for D in DATA))
for r in RANKS:
    N = sk.n_params(r)
    print(f"{N:>8,}  " + "".join(f"{L:>11.4f}" for (n, d, L, _) in rows if n == N))
print("contexts seen in training: " + ", ".join(f"{s:,}" for (_, _, _, s) in rows[::len(RANKS)]) + f" of {sk.K:,}")

N = np.array([x[0] for x in rows], float)
D = np.array([x[1] for x in rows], float)
L = np.array([x[2] for x in rows])
E, A, B, al, be = sk.fit_law(N, D, L)
res = L - sk.law(N, D, E, A, B, al, be)
print("\nPart 3. Fitted law on all 25 points")
print(f"E {E:.4f}  A {A:.6g}  B {B:.6g}  alpha {al:.4f}  beta {be:.4f}")
print(f"largest absolute residual {np.abs(res).max():.4f} nats; fitted E minus true floor {E - floor:+.3f} nats")
print("residuals, observed minus fitted (nats):")
for i, r in enumerate(RANKS):
    print(f"{sk.n_params(r):>8,}  " + "".join(f"{x:>+11.4f}" for x in res[i::len(RANKS)]))
ok = D / N >= 20
E2, A2, B2, al2, be2 = sk.fit_law(N[ok], D[ok], L[ok])
res2 = L[ok] - sk.law(N[ok], D[ok], E2, A2, B2, al2, be2)
print(f"refit on the {ok.sum()} points with at least 20 examples per parameter: E {E2:.3f}  alpha {al2:.3f}  "
      f"beta {be2:.3f}; largest absolute residual {np.abs(res2).max():.4f} nats")

g = sk.Rng(3103)
boot = []
for _ in range(200):
    idx = np.array([g.index(len(L)) for _ in range(len(L))])
    boot.append(sk.fit_law(N[idx], D[idx], L[idx]))
boot = np.array(boot)
print("\nPart 4. Bootstrap over the 25 points (200 resamples, 2.5th and 97.5th percentiles)")
for j, name in ((0, "E"), (3, "alpha"), (4, "beta")):
    lo, hi = np.percentile(boot[:, j], [2.5, 97.5])
    print(f"{name:<6} {lo:.3f} to {hi:.3f}")

print("\nPart 5. Extrapolation: fit on the smaller 16 points, predict the 9 largest")
small = (N <= np.sort(np.unique(N))[3]) & (D <= np.sort(np.unique(D))[3])
Es, As, Bs, als, bes = sk.fit_law(N[small], D[small], L[small])
pred = sk.law(N[~small], D[~small], Es, As, Bs, als, bes)
err = pred - L[~small]
print(f"fit on {small.sum()} points: E {Es:.3f}  alpha {als:.3f}  beta {bes:.3f}")
print(f"held-out 9 points: mean error {err.mean():+.4f}, largest absolute error {np.abs(err).max():.4f} nats")

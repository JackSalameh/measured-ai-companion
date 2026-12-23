"""WB3.1-b Compute planner: training compute from a transformer's shape, the compute-optimal model size
and data under a published parametric fit, and how much the answer moves when the fit's constants move.

Published constants used (ledger rows): Hoffmann et al. (2022) Eq. 10: E 1.69, A 406.4, B 410.7,
alpha 0.34, beta 0.28 (L-539); Besiroglu et al. (2024) refit: E 1.8172, A 482.01, B 2085.43,
alpha 0.3478, beta 0.3658 (L-540); Gopher's budget 5.76e23 FLOPs (L-539); allocation exponents
a = 0.73 (Kaplan et al.) and a = 0.50 (Hoffmann et al., Approach 1) (L-538, L-539)."""
import math

import numpy as np

FITS = {"Hoffmann et al. 2022": (1.69, 406.4, 410.7, 0.34, 0.28),
        "Besiroglu et al. 2024": (1.8172, 482.01, 2085.43, 0.3478, 0.3658)}
GOPHER = 5.76e23


def matmul_flops_per_token(d, n_layer, n_ctx):
    """Forward-pass FLOPs per token, counted from the shapes of the matrix products (2 FLOPs per
    multiply-add). Per layer: Q, K, V and output projections (4 of d x d), feed-forward d x 4d and 4d x d,
    then attention scores (q . k over n_ctx positions) and the weighted sum of values."""
    weights = n_layer * (4 * d * d + 2 * d * 4 * d)
    attn = n_layer * (2 * n_ctx * d)
    return 2 * weights + attn, weights


def optimum(C, E, A, B, al, be):
    """Minimise E + A/N^al + B/D^be subject to 6 N D = C (closed form)."""
    G = (al * A / (be * B)) ** (1.0 / (al + be))
    N = G * (C / 6.0) ** (be / (al + be))
    return N, C / (6.0 * N)


def optimum_numeric(C, E, A, B, al, be):
    N = np.logspace(6, 14, 400001)
    L = E + A / N ** al + B / (C / (6 * N)) ** be
    return N[L.argmin()]


print("Part 1. Training compute from the shape of a transformer")
for d, n_layer, n_ctx in ((768, 12, 1024), (768, 12, 8192), (4096, 32, 8192)):
    fwd, N = matmul_flops_per_token(d, n_layer, n_ctx)
    print(f"d_model {d:>5}, layers {n_layer:>2}, context {n_ctx:>5}: N = {N:.3e} (12 n_layer d^2 = {12 * n_layer * d * d:.3e}); "
          f"forward {fwd:.3e} FLOPs/token = {fwd / N:.3f} N; attention share {(fwd - 2 * N) / fwd:.1%}")
print("training = forward + backward (about twice the forward) = about 6N FLOPs per token when attention is small")

print("\nPart 2. Compute-optimal size and data, C = 6 N D")
for name, p in FITS.items():
    print(f"{name}: N* grows as C^{p[4] / (p[3] + p[4]):.3f}, D* as C^{p[3] / (p[3] + p[4]):.3f}")
    for C in (1e20, 1e22, GOPHER, 1e25):
        N, D = optimum(C, *p)
        Nn = optimum_numeric(C, *p)
        print(f"  C {C:.2e}: N {N:.3e}, D {D:.3e}, tokens per parameter {D / N:6.1f}, "
              f"loss {p[0] + p[1] / N ** p[3] + p[2] / D ** p[4]:.3f}  (grid search N {Nn:.3e}, rel. diff {abs(Nn - N) / N:.1e})")
print("Chinchilla as trained: 70e9 parameters, 1.4e12 tokens = 20.0 tokens per parameter")
print(f"6ND for Chinchilla {6 * 70e9 * 1.4e12:.2e} and Gopher {6 * 280e9 * 300e9:.2e} FLOPs (the paper gives 5.76e23 for both)")

print("\nPart 3. Sensitivity at Gopher's budget (Hoffmann et al. constants, one at a time)")
base = FITS["Hoffmann et al. 2022"]
N0, _ = optimum(GOPHER, *base)
for i, name in ((1, "A"), (2, "B"), (3, "alpha"), (4, "beta")):
    for f in (0.95, 1.05):
        p = list(base)
        p[i] *= f
        N, D = optimum(GOPHER, *p)
        print(f"{name:<5} x {f:.2f}: optimal N {N:.3e} ({N / N0 - 1:+.0%}), tokens per parameter {D / N:7.1f}")

print("\nPart 4. Ten times more compute: how much larger should the model be?")
for name, a in (("Kaplan et al. 2020 (a = 0.73)", 0.73), ("Hoffmann et al. 2022 (a = 0.50)", 0.50)):
    print(f"{name}: model x {10 ** a:.2f}, data x {10 ** (1 - a):.2f}")

print("\nPart 5. One model, two metrics: per-token accuracy p against exact match of a 10-token answer")
print("p      per-token loss -ln p   exact match p^10")
for p in (0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99):
    print(f"{p:.2f}   {-math.log(p):.4f}                {p ** 10:.4f}")

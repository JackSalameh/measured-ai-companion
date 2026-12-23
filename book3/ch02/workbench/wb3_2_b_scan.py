"""WB3.2-b Scan two ways: a selective state-space recurrence computed step by step and with a parallel
(associative) scan, which must agree; and a time-invariant one computed as a convolution, which a
selective one cannot be (Gu and Dao 2023, L-550).

Model (one layer, D channels, state size N per channel, diagonal A as in Mamba):
  Delta_t = softplus(w * x_t + c)                      (input-dependent step, per channel)
  A_bar_t = exp(Delta_t * A),  B_bar_t = (exp(Delta_t * A) - 1) / A * B_t   (zero-order hold, diagonal A)
  h_t = A_bar_t * h_{t-1} + B_bar_t * x_t,   y_t = sum over the state of C_t * h_t
Random numbers from the series generator Rng (seed 3201)."""
import math
import pathlib
import sys

import numpy as np

DATA = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "workbench" / "data").is_dir()) / "workbench" / "data"
sys.path.insert(0, str(DATA))
from rng import Rng  # noqa: E402

L, D, N = 256, 4, 16
g = Rng(3201)


def normals(shape, sd=1.0):
    return np.array([g.normal(0.0, sd) for _ in range(int(np.prod(shape)))]).reshape(shape)


x = normals((L, D))
A = -np.exp(normals((D, N), 0.5))            # negative real parts: a stable, decaying state
w, c = normals((D,), 0.5), normals((D,), 0.5)
Bt, Ct = normals((L, N), 0.5), normals((L, N), 0.5)   # selective: B and C depend on the step

delta = np.log1p(np.exp(w * x + c))                  # softplus, shape (L, D)
dA = delta[:, :, None] * A[None]                     # (L, D, N)
a = np.exp(dA)
b = (np.exp(dA) - 1.0) / A[None] * Bt[:, None, :] * x[:, :, None]


def sequential(a, b):
    h = np.zeros(a.shape[1:])
    out = np.empty_like(a)
    for t in range(a.shape[0]):
        h = a[t] * h + b[t]
        out[t] = h
    return out


def parallel_scan(a, b):
    """Hillis-Steele inclusive scan with the associative operator
    (a1, b1) then (a2, b2)  ->  (a1 * a2, a2 * b1 + b2); ceil(log2 L) rounds."""
    A_, B_ = a.copy(), b.copy()
    step, rounds = 1, 0
    while step < A_.shape[0]:
        A_prev, B_prev = A_[:-step].copy(), B_[:-step].copy()
        B_[step:] = A_[step:] * B_prev + B_[step:]
        A_[step:] = A_[step:] * A_prev
        step, rounds = 2 * step, rounds + 1
    return B_, rounds


hs = sequential(a, b)
hp, rounds = parallel_scan(a, b)
ys = (hs * Ct[:, None, :]).sum(axis=2)
yp = (hp * Ct[:, None, :]).sum(axis=2)
print("Part 1. Selective recurrence: sequential loop against parallel scan")
print(f"length {L}, channels {D}, state {N} per channel")
print(f"sequential steps {L}; parallel rounds {rounds} (ceil(log2 {L}) = {math.ceil(math.log2(L))})")
print(f"largest |y_seq - y_par| = {np.abs(ys - yp).max():.2e}; largest |y| = {np.abs(ys).max():.3f}")

print("\nPart 2. Zero-order hold against the first-order (Euler) step")
a_e, b_e = 1.0 + dA, delta[:, :, None] * Bt[:, None, :] * x[:, :, None]
ye = (sequential(a_e, b_e) * Ct[:, None, :]).sum(axis=2)
print(f"Delta ranges from {delta.min():.3f} to {delta.max():.3f}; |Delta * A| up to {np.abs(dA).max():.2f}")
print(f"steps with |Delta * A| > 2, where the Euler factor 1 + Delta * A has magnitude above 1: "
      f"{int((np.abs(dA) > 2).sum())} of {dA.size}")
print(f"largest |y| with zero-order hold {np.abs(ys).max():.3f}; with Euler {np.abs(ye).max():.2e} (diverged)")

print("\nPart 3. Time-invariant case: recurrence equals a convolution; the selective case does not")
d0 = np.full(D, 0.1)
a_ti = np.exp(d0[:, None] * A)                                # same at every step
bvec = (a_ti - 1.0) / A * 0.5                                 # fixed B = 0.5 for every state
Cvec = np.full(N, 0.5)
b_ti = bvec[None] * x[:, :, None]
y_rec = (sequential(np.broadcast_to(a_ti, (L, D, N)).copy(), b_ti) * Cvec).sum(axis=2)
K = np.array([(a_ti ** k * bvec * Cvec).sum(axis=1) for k in range(L)])      # kernel K_k = C A^k B, (L, D)
y_conv = np.array([[np.dot(K[:t + 1, d][::-1], x[:t + 1, d]) for d in range(D)] for t in range(L)])
print(f"time-invariant: largest |y_recurrence - y_convolution| = {np.abs(y_rec - y_conv).max():.2e}")
print("selective: A_bar, B_bar and C change with t, so no single kernel K exists; only the scan applies")

print("\nPart 4. Memory during generation, one layer of this size")
print(f"recurrent state {D * N} numbers at every step; an attention layer with {D} channels would cache "
      f"{2 * D} numbers per past token: {2 * D * L} after {L} tokens")

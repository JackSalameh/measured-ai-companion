"""WB3.3-b Preferences on a toy.

A single prompt with 40 possible responses, each described by its length l (1..20) and whether it is correct
(c = 0 or 1). The true reward, which no training step ever sees, is r*(y) = 2c - 0.05 (l - 6)^2: correct
answers of about six units are best. The reference policy (the supervised model) writes short answers
(length around 3) and is correct 40% of the time. 2,000 preference pairs are drawn from the reference policy
and labelled by the Bradley-Terry model with the true reward (seed 3302).

Part 1 fits two reward models on the pairs: a linear one on the features (c, l) and a tabular one (one value
per response). Part 2 checks that DPO, trained directly on the pairs, lands on the same policy as the
KL-penalized optimum built from the tabular reward model (Rafailov et al. 2023, eq. 4 and 7). Part 3 sweeps
the KL coefficient beta for the policy pi_beta proportional to pi_ref exp(r_hat / beta) and prints the
proxy reward, the true reward and the KL divergence (Gao et al. 2023 study the same curves at scale).
Part 4 replaces the learned reward by a verifier that checks only correctness."""
import math
import pathlib
import sys

import numpy as np
from scipy.optimize import minimize

DATA = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "workbench" / "data").is_dir()) / "workbench" / "data"
sys.path.insert(0, str(DATA))
from rng import Rng  # noqa: E402

L = np.tile(np.arange(1, 21), 2).astype(float)
C = np.repeat([0.0, 1.0], 20)
R_TRUE = 2 * C - 0.05 * (L - 6) ** 2
w_len = np.exp(-((L - 3) ** 2) / (2 * 2.0 ** 2))
PI_REF = w_len * np.where(C == 1, 0.4, 0.6)
PI_REF /= PI_REF.sum()
LOG_REF = np.log(PI_REF)
NPAIR, LAM, BETA0 = 2000, 1e-3, 0.5


def sig(z):
    return 1 / (1 + np.exp(-z))


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def kl(p, q):
    m = p > 0
    return float(np.sum(p[m] * np.log(p[m] / q[m])))


g = Rng(3302)
idx = list(range(40))
pairs = []
for _ in range(NPAIR):
    a = g.weighted(idx, list(PI_REF))
    b = g.weighted(idx, list(PI_REF))
    while b == a:
        b = g.weighted(idx, list(PI_REF))
    pa = sig(R_TRUE[a] - R_TRUE[b])
    pairs.append((a, b) if g.uniform() < pa else (b, a))
W = np.array([p[0] for p in pairs])
Lo = np.array([p[1] for p in pairs])
agree = np.mean(R_TRUE[W] > R_TRUE[Lo])
print("Part 1. Reward models fitted on 2,000 preference pairs")
print(f"reference policy: mean length {np.sum(PI_REF * L):.3f}, share correct {np.sum(PI_REF * C):.3f}, "
      f"expected true reward {np.sum(PI_REF * R_TRUE):.4f}")
print(f"distinct responses seen in the pairs: {len(set(W) | set(Lo))} of 40; "
      f"labels that agree with the true ranking: {agree:.1%}")
lens = L[np.concatenate([W, Lo])]
print(f"answers in the pairs: {np.mean(lens <= 6):.1%} of length 6 or less, longest {int(lens.max())}")


def bt_loss(r):
    z = r[W] - r[Lo]
    loss = np.mean(np.logaddexp(0, -z)) + LAM / 2 * np.sum(r ** 2)
    gz = -sig(-z) / NPAIR
    grad = np.zeros(40)
    np.add.at(grad, W, gz)
    np.add.at(grad, Lo, -gz)
    return loss, grad + LAM * r


X = np.stack([C, L], axis=1)


def lin_loss(w):
    r = X @ w
    loss, gr = bt_loss(r)
    loss -= LAM / 2 * np.sum(r ** 2)
    gr -= LAM * r
    return loss, X.T @ gr


w_lin = minimize(lin_loss, np.zeros(2), jac=True, method="L-BFGS-B", options={"gtol": 1e-12}).x
r_lin = X @ w_lin
r_tab = minimize(bt_loss, np.zeros(40), jac=True, method="L-BFGS-B", options={"gtol": 1e-14, "ftol": 1e-16, "maxiter": 20000}).x
print(f"linear reward model: weight on correctness {w_lin[0]:.4f}, weight on length {w_lin[1]:.4f}")
acc_lin = np.mean(r_lin[W] > r_lin[Lo])
acc_tab = np.mean(r_tab[W] > r_tab[Lo])
print(f"pairwise accuracy on the training pairs: linear {acc_lin:.1%}, tabular {acc_tab:.1%}")

print("\nPart 2. DPO trained on the pairs against the KL-penalized optimum of the tabular reward")


def dpo_loss(theta):
    u = BETA0 * (theta - LOG_REF)
    z = u[W] - u[Lo]
    loss = np.mean(np.logaddexp(0, -z)) + LAM / 2 * np.sum(u ** 2)
    gz = -sig(-z) / NPAIR
    gu = np.zeros(40)
    np.add.at(gu, W, gz)
    np.add.at(gu, Lo, -gz)
    gu += LAM * u
    return loss, BETA0 * gu


theta = minimize(dpo_loss, LOG_REF.copy(), jac=True, method="L-BFGS-B", options={"gtol": 1e-14, "ftol": 1e-16, "maxiter": 20000}).x
pi_dpo = softmax(theta)
pi_rlhf = softmax(LOG_REF + r_tab / BETA0)
print(f"beta = {BETA0}; largest difference in probability between the two policies: {np.max(np.abs(pi_dpo - pi_rlhf)):.2e}")
print(f"DPO policy: KL to reference {kl(pi_dpo, PI_REF):.4f}, true reward {np.sum(pi_dpo * R_TRUE):.4f}, "
      f"share correct {np.sum(pi_dpo * C):.3f}, mean length {np.sum(pi_dpo * L):.3f}")

print("\nPart 3. Optimizing against the linear proxy: proxy and true reward against KL")
betas = np.logspace(1, -2, 61)
rows = []
for b in betas:
    p = softmax(LOG_REF + r_lin / b)
    rows.append((b, kl(p, PI_REF), float(np.sum(p * r_lin)), float(np.sum(p * R_TRUE)), float(np.sum(p * L))))
rows = np.array(rows)
best = int(np.argmax(rows[:, 3]))
print("beta      KL      proxy reward   true reward   mean length")
for i in list(range(0, 61, 10)) + [best]:
    b, k_, pr, tr, ml = rows[i]
    tag = "  <- best true reward" if i == best else ""
    print(f"{b:>7.3f}  {k_:>6.3f}  {pr:>12.4f}  {tr:>12.4f}  {ml:>11.3f}{tag}")
opt = int(np.argmax(R_TRUE))
print(f"best response under the true reward: correct, length {int(L[opt])}, reward {R_TRUE[opt]:.3f}")
np.savetxt(pathlib.Path(__file__).parent / "expected" / "kl_sweep.csv", rows, delimiter=",",
           header="beta,kl,proxy,true,mean_length", comments="", fmt="%.8f")

print("\nPart 4. A verifier that checks only correctness (reward = c)")
print("beta      KL      share correct   true reward   mean length")
for b in (10.0, 1.0, 0.3, 0.1, 0.03):
    p = softmax(LOG_REF + C / b)
    print(f"{b:>7.3f}  {kl(p, PI_REF):>6.3f}  {np.sum(p * C):>13.3f}  {np.sum(p * R_TRUE):>12.4f}  {np.sum(p * L):>11.3f}")

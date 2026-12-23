"""Answers to the lab and the stretch challenge of chapter 3 (Volume III).
Lab: DPO on the WB3.3-b pairs at three values of beta.
Stretch: the KL sweep of part 3 with the tabular reward model in place of the linear one."""
import contextlib
import io

import numpy as np
from scipy.optimize import minimize

with contextlib.redirect_stdout(io.StringIO()):
    import wb3_3_b_preferences as b

print("Lab. DPO at three values of beta (same pairs, same penalty)")
print("beta    KL      true reward   share correct   mean length")
for beta in (0.1, 0.5, 2.0):
    b.BETA0 = beta
    th = minimize(b.dpo_loss, b.LOG_REF.copy(), jac=True, method="L-BFGS-B",
                  options={"gtol": 1e-14, "ftol": 1e-16, "maxiter": 20000}).x
    p = b.softmax(th)
    print(f"{beta:>5.1f}  {b.kl(p, b.PI_REF):>6.3f}  {np.sum(p * b.R_TRUE):>12.4f}  {np.sum(p * b.C):>13.3f}  {np.sum(p * b.L):>11.3f}")

print("\nStretch. KL sweep against the tabular reward model")
rows = []
for beta in np.logspace(1, -2, 61):
    p = b.softmax(b.LOG_REF + b.r_tab / beta)
    rows.append((beta, b.kl(p, b.PI_REF), float(np.sum(p * b.r_tab)), float(np.sum(p * b.R_TRUE))))
rows = np.array(rows)
i = int(np.argmax(rows[:, 3]))
print("beta      KL      proxy reward   true reward")
for j in sorted({0, 20, 30, 40, 60, i}):
    print(f"{rows[j, 0]:>7.3f}  {rows[j, 1]:>6.3f}  {rows[j, 2]:>12.4f}  {rows[j, 3]:>12.4f}" + ("  <- best true reward" if j == i else ""))
top = int(np.argmax(b.r_tab))
seen = sorted(set(b.W) | set(b.Lo))
n_top = int(np.sum(b.W == top) + np.sum(b.Lo == top))
print(f"response with the highest tabular reward: correct {int(b.C[top])}, length {int(b.L[top])}, "
      f"true reward {b.R_TRUE[top]:.3f}, appears in {n_top} pairs")
best_seen = max(seen, key=lambda k: b.R_TRUE[k])
print(f"best seen response under the true reward: correct {int(b.C[best_seen])}, length {int(b.L[best_seen])}, true reward {b.R_TRUE[best_seen]:.3f}")
print(f"tabular reward of unseen responses: {b.r_tab[[k for k in range(40) if k not in seen]].max():.1e} at most in absolute value")

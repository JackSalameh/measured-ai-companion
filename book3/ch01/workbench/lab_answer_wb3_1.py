"""Answer to the chapter 1 lab (Volume III): fit only the runs with D >= 2^22.

With two data amounts, the data term B / D^beta has to produce only two values, one per column, and
E, B and beta together have one degree of freedom too many. This program shows it with a profile: for
each fixed beta it finds the best E, A, B and alpha, and prints the objective, which does not change.
Reads the 25 losses from expected/wb3_1_a_scaling_sweep.txt (printed to 4 decimals)."""
import pathlib
import re

import numpy as np
from scipy.optimize import minimize

import scalekit as sk

txt = (pathlib.Path(__file__).parent / "expected" / "wb3_1_a_scaling_sweep.txt").read_text(encoding="utf-8")
lines = txt.splitlines()
i = next(k for k, l in enumerate(lines) if l.startswith("params N"))
Ds = [int(x.replace(",", "")) for x in re.findall(r"D=\s*([\d,]+)", lines[i])]
N, D, L = [], [], []
for l in lines[i + 1:i + 6]:
    f = l.split()
    for d, x in zip(Ds, f[1:]):
        N.append(float(f[0].replace(",", ""))), D.append(float(d)), L.append(float(x))
N, D, L = map(np.array, (N, D, L))
m = D >= 2 ** 22
N, D, L = N[m], D[m], L[m]
lN, lD, lL = np.log(N), np.log(D), np.log(L)
print(f"runs with D >= 2^22: {m.sum()} ({len(set(D.tolist()))} data amounts)")


def best_at(beta):
    def obj(q):
        a, b, e, al = q
        return sk.huber(np.logaddexp(np.logaddexp(a - al * lN, b - beta * lD), e) - lL).sum()
    best = None
    for a0 in (5.0, 8.0, 11.0):
        for b0 in (0.0, 5.0, 10.0, 15.0):
            for e0 in (0.5, 1.0, 1.13):
                r = minimize(obj, [a0, b0, e0, 1.2], method="Nelder-Mead",
                             options=dict(xatol=1e-12, fatol=1e-18, maxiter=40000, maxfev=40000))
                if best is None or r.fun < best.fun:
                    best = r
    a, b, e, al = best.x
    return best.fun, np.exp(e), al


print("profile: beta fixed, the other four constants fitted")
print("beta    objective           E       alpha")
for beta in (0.01, 0.1, 0.25, 0.5, 1.0, 2.0):
    fun, E, al = best_at(beta)
    print(f"{beta:<6}  {fun:.10e}  {E:.3f}   {al:.3f}")
res_fun, E1, al1 = best_at(1.0)
E, A, B, al, be = sk.fit_law(N, D, L)
res = L - sk.law(N, D, E, A, B, al, be)
print(f"largest absolute residual of the full fit {np.abs(res).max():.4f} nats")

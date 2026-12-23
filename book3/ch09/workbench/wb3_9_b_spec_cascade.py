"""WB3.9-b Speculation and cascade (chapter 9, Volume III).

Part 1  speculative decoding: expected tokens per target call and walltime factor (Leviathan et al. 2023,
        Eq. 1 and Theorem 3.8) against a simulation of i.i.d. acceptances; the best draft length.
Part 2  the formula on the paper's own appendix table (alpha, gamma, c): its predicted factors and the measured ones.
Part 3  the acceptance rule keeps the target distribution: a five-token toy, one million draws.
Part 4  P1 milestone: a triage cascade on the helpdesk tickets (Volume II folds, seed 2103). Stage 1 routes a
        ticket automatically when its gate accepts; otherwise the ticket goes to the human triage desk.
        Cost per completed ticket and an SLO on time to queue, with a simulated desk.
Seeds 9101 onward. Run: python wb3_9_b_spec_cascade.py (about 20 s)."""
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(next(q for q in pathlib.Path(__file__).resolve().parents if (q / "series_paths.py").exists())))
import series_paths as SP  # noqa: E402
sys.path.insert(0, str(SP.volume(2) / "ch01" / "workbench"))
import p1_pipeline as p1  # noqa: E402


def tokens_per_call(alpha, gamma):
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)


def walltime_factor(alpha, gamma, c):
    return tokens_per_call(alpha, gamma) / (gamma * c + 1)


def simulate_tokens(alpha, gamma, runs, rng):
    acc = rng.random((runs, gamma)) < alpha
    first_reject = np.where(acc.all(1), gamma, acc.argmin(1))   # accepted drafts before the first rejection
    return first_reject + 1                                       # plus one token from the target model


rng = np.random.default_rng(9101)
print("Part 1. Speculative decoding with i.i.d. acceptances: expected tokens per target call, formula vs simulation")
print(f"  {'alpha':>6}{'gamma':>6}{'formula':>9}{'simulated':>11}{'factor c=0.05':>15}{'best gamma (c=0.05)':>21}")
worst = 0.0
for alpha in (0.5, 0.6, 0.7, 0.8, 0.9):
    for gamma in (2, 4, 8):
        f = tokens_per_call(alpha, gamma)
        s = simulate_tokens(alpha, gamma, 200_000, rng).mean()
        worst = max(worst, abs(s - f) / f)
        best = max(range(1, 31), key=lambda g: walltime_factor(alpha, g, 0.05))
        print(f"  {alpha:>6.1f}{gamma:>6}{f:>9.3f}{s:>11.3f}{walltime_factor(alpha, gamma, 0.05):>15.3f}"
              f"{best:>8} ({walltime_factor(alpha, best, 0.05):.2f}x)")
print(f"  largest relative gap, simulation vs formula: {worst:.4f} (200,000 runs each)")
for c in (0.05, 0.2, 0.5):
    lo = min(a / 100 for a in range(1, 100) if any(walltime_factor(a / 100, g, c) > 1 for g in range(1, 31)))
    print(f"  cost ratio c = {c}: some gamma gives a speedup once alpha >= {lo:.2f} (Corollary 3.9: whenever alpha > c)")

print("\nPart 2. Leviathan et al. 2023, appendix table (T5-XXL target, T5X; c from profiler traces): "
      "the formula against the paper's EXP and EMP columns")
TAB = [("EnDe", "T5-small", 0, 7, 0.75, 0.02, 3.2, 3.4), ("EnDe", "T5-base", 0, 7, 0.80, 0.04, 3.3, 2.8),
       ("EnDe", "T5-large", 0, 7, 0.82, 0.11, 2.5, 1.7), ("EnDe", "T5-small", 1, 7, 0.62, 0.02, 2.3, 2.6),
       ("EnDe", "T5-base", 1, 5, 0.68, 0.04, 2.4, 2.4), ("EnDe", "T5-large", 1, 3, 0.71, 0.11, 2.0, 1.4),
       ("CNNDM", "T5-small", 0, 5, 0.65, 0.02, 2.4, 3.1), ("CNNDM", "T5-base", 0, 5, 0.73, 0.04, 2.6, 3.0),
       ("CNNDM", "T5-large", 0, 3, 0.74, 0.11, 2.0, 2.2), ("CNNDM", "T5-small", 1, 5, 0.53, 0.02, 1.9, 2.3),
       ("CNNDM", "T5-base", 1, 3, 0.55, 0.04, 1.8, 2.2), ("CNNDM", "T5-large", 1, 3, 0.56, 0.11, 1.6, 1.7)]
print(f"  {'task':<7}{'draft':<10}{'T':>3}{'gamma':>6}{'alpha':>7}{'c':>6}{'ours':>7}{'EXP':>6}{'EMP':>6}{'EMP/EXP':>9}")
ratios, same, gap = [], 0, 0.0
for task, dm, T, g, a, c, exp_, emp in TAB:
    ours = walltime_factor(a, g, c)
    same += round(ours, 1) == exp_
    gap = max(gap, abs(ours - exp_))
    ratios.append(emp / exp_)
    print(f"  {task:<7}{dm:<10}{T:>3}{g:>6}{a:>7.2f}{c:>6.2f}{ours:>7.2f}{exp_:>6.1f}{emp:>6.1f}{emp / exp_:>9.2f}")
print(f"  the formula with the printed alpha and c gives EXP to the printed digit in {same} of {len(TAB)} rows "
      f"(largest gap {gap:.2f}; alpha and c are printed to two digits); measured/predicted from "
      f"{min(ratios):.2f} to {max(ratios):.2f}; measured below predicted in "
      f"{sum(r < 1 for r in ratios)} of {len(TAB)} rows")

print("\nPart 3. The acceptance rule: draft q proposes, target p decides (accept with min(1, p/q), else resample "
      "from max(p - q, 0) normalized)")
p = np.array([0.40, 0.25, 0.20, 0.10, 0.05])
q = np.array([0.20, 0.20, 0.20, 0.20, 0.20])
n = 1_000_000
rng = np.random.default_rng(9102)
x = rng.choice(5, n, p=q)
keep = rng.random(n) < np.minimum(1, p[x] / q[x])
resid = np.maximum(p - q, 0)
resid /= resid.sum()
out = np.where(keep, x, rng.choice(5, n, p=resid))
freq = np.bincount(out, minlength=5) / n
print("  target p:     " + "  ".join(f"{v:.3f}" for v in p))
print("  draft q:      " + "  ".join(f"{v:.3f}" for v in q))
print("  output freq.: " + "  ".join(f"{v:.3f}" for v in freq))
print(f"  largest gap |freq - p| = {np.abs(freq - p).max():.4f}; acceptance rate {keep.mean():.4f} "
      f"(theory: sum of min(p, q) = {np.minimum(p, q).sum():.4f})")
q2 = np.array([0.05, 0.10, 0.20, 0.25, 0.40])
print(f"  a draft that reverses the order of p: acceptance {np.minimum(p, q2).sum():.2f}; the output is still p, "
      f"but at gamma = 4 and c = 0.05 the factor is {walltime_factor(np.minimum(p, q2).sum(), 4, 0.05):.2f}")


# ---------------------------------------------------------------- Part 4: the P1 cascade
def posterior(m, t):
    ws = [w for w in p1.words(t) if w in m.like[p1.QUEUES[0]]]
    s = np.array([m.prior[qq] + sum(m.like[qq][w] for w in ws) for qq in p1.QUEUES])
    s = np.exp(s - s.max())
    return s / s.sum()


texts, y, groups = p1.load()
splits = {"random 5-fold": p1.mk.kfold(len(y), p1.K, p1.SEED),
          "grouped by template": p1.mk.group_kfold(groups, p1.K, p1.SEED)}
print(f"\nPart 4. P1 cascade: {len(texts)} tickets, {len(set(groups.tolist()))} templates, Volume II folds (seed {p1.SEED}). "
      "Stage 1: naive Bayes (NB) and rules v2; stage 2: the human triage desk")
K_MIS = (2, 5, 10)
policies, AUTO, ORDER = {}, {}, {}
for sname, sp in splits.items():
    P, Y, R = [], [], []
    for tr, te in sp:
        m = p1.NaiveBayes().fit([texts[i] for i in tr], [y[i] for i in tr])
        for i in te:
            P.append(posterior(m, texts[i]))
            Y.append(y[i])
            R.append(p1.Rules().predict(texts[i]))
    P, Y, R = np.array(P), np.array(Y), np.array(R)
    ORDER[sname] = np.concatenate([te for _, te in sp])
    nb = np.array(p1.QUEUES)[P.argmax(1)]
    conf = P.max(1)
    gates = {"all to the desk": (np.zeros(len(Y), bool), nb), "rules v2 alone": (np.ones(len(Y), bool), R),
             "NB alone": (np.ones(len(Y), bool), nb), "NB if confidence >= 0.99": (conf >= 0.99, nb),
             "NB and rules agree": (nb == R, nb)}
    print(f"  {sname}: NB accuracy {np.mean(nb == Y):.3f}, rules v2 accuracy {np.mean(R == Y):.3f}")
    print(f"    {'policy':<26}{'automatic':>10}{'right when automatic':>22}" + "".join(f"{'cost k=' + str(k):>10}" for k in K_MIS))
    for name, (auto, pred) in gates.items():
        cov = auto.mean()
        acc = float(np.mean(pred[auto] == Y[auto])) if auto.any() else float("nan")
        wrong = np.sum(auto & (pred != Y)) / len(Y)
        costs = [(1 - cov) * 1.0 + wrong * k for k in K_MIS]     # desk = 1 unit per ticket, model ~ 0
        policies[(sname, name)] = (cov, acc, wrong, costs)
        if name == "NB and rules agree":
            AUTO[sname] = ORDER[sname][auto]
        acc_s = f"{acc:.3f}" if auto.any() else "-"
        print(f"    {name:<26}{cov:>10.3f}{acc_s:>22}" + "".join(f"{cst:>10.3f}" for cst in costs))
cov_g, _, wrong_g, _ = policies[("grouped by template", "NB and rules agree")]
_, _, wrong_r, _ = policies[("grouped by template", "rules v2 alone")]
k_star = (1 - cov_g) / (wrong_r - wrong_g)
print(f"  on unseen templates, the agreement cascade beats rules alone when a misroute costs more than "
      f"{k_star:.1f} desk triages")


def wilson(k, n, z=1.959963984540054):
    ph = k / n
    d = 1 + z * z / n
    mid = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return mid - h, mid + h


for sname in splits:
    cov, acc, _, _ = policies[(sname, "NB and rules agree")]
    k = round(cov * len(y))
    lo, hi = wilson(round(acc * k), k)
    print(f"  agreement cascade, {sname}: {round(acc * k)} of {k} automatic tickets right, Wilson 95% {lo:.3f} to {hi:.3f}"
          f" (tickets of one template are not independent: {len(set(groups[AUTO[sname]].tolist()))} templates)")
cv = policies[("grouped by template", "NB if confidence >= 0.99")]
print(f"  NB at confidence >= 0.99 on unseen templates: {cv[0]:.3f} of tickets, right on {cv[1]:.3f} of them")


def desk(rate_per_h, share, agents, minutes, hours, seed):
    """FCFS desk with `agents` people, exponential triage times; returns waits (minutes) of escalated tickets."""
    r = np.random.default_rng(seed)
    lam = rate_per_h * share / 60.0
    if lam == 0:
        return np.zeros(1)
    t, arr = 0.0, []
    while t < hours * 60:
        t += r.exponential(1 / lam)
        arr.append(t)
    free = np.zeros(agents)
    waits = []
    for a in arr:
        j = free.argmin()
        start = max(a, free[j])
        free[j] = start + r.exponential(minutes)
        waits.append(start - a)
    return np.array(waits)


RATE, AGENTS, MIN, HOURS = 50, 3, 3.0, 2000
SLO_MIN = 10
print(f"\n  SLO check: {RATE} tickets/hour, {AGENTS} desk agents, triage {MIN:.0f} min on average (exponential), "
      f"{HOURS} h simulated; SLO: 95% of escalated tickets start triage within {SLO_MIN} min")
print(f"    {'policy':<26}{'split':<22}{'to desk':>9}{'load':>7}{'p50 (9103)':>11}{'wait p95 (10 seeds)':>22}{'SLO':>8}")
for name in ("all to the desk", "NB and rules agree"):
    for sname in splits:
        share = 1 - policies[(sname, name)][0]
        runs = [desk(RATE, share, AGENTS, MIN, HOURS, sd) for sd in range(9103, 9113)]
        rho = RATE * share * MIN / 60 / AGENTS
        p95 = [np.percentile(w, 95) for w in runs]
        met = sum(v <= SLO_MIN for v in p95)
        print(f"    {name:<26}{sname:<22}{share:>9.3f}{rho:>7.2f}{np.percentile(runs[0], 50):>11.1f}"
              f"{min(p95):>13.1f} to {max(p95):>4.1f}{str(met) + '/10 met':>11}")

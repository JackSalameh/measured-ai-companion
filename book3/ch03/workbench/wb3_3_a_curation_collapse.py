"""WB3.3-a Curation and collapse.

Part 1 curates the helpdesk tickets of the series (workbench/data/out/tickets.csv, frozen v1.0) for a
fine-tuning split: exact duplicates, near duplicates after masking numbers, and a contamination check
between a training period (January to April) and an evaluation period (May and June).
Parts 2 and 3 reproduce, in miniature, the two mechanisms of model collapse described by Shumailov et al.
(2024): a Gaussian refitted generation after generation on samples of its own previous fit, whose
variance shrinks toward zero; and a discrete distribution refitted on its own samples, which loses its
rare values first. Random numbers from the series generator Rng (seeds 3301 to 3303)."""
import csv
import json
import math
import pathlib
import re
import sys
from collections import Counter

import numpy as np
from scipy.special import digamma

DATA = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "workbench" / "data").is_dir()) / "workbench" / "data"
sys.path.insert(0, str(DATA))
from rng import Rng  # noqa: E402
sys.path.insert(0, str(next(q for q in pathlib.Path(__file__).resolve().parents if (q / "series_paths.py").exists())))
import series_paths as SP  # noqa: E402

CUTOFF = "2026-04-30"


def norm(text):
    """Lower case, numbers masked, end punctuation dropped: the ticket's template."""
    return re.sub(r"\d+", "#", text.lower()).strip(" .?!")


def words(text):
    return set(re.findall(r"[a-z#]+", norm(text)))


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0


rows = list(csv.DictReader(open(DATA / "out" / "tickets.csv", encoding="utf-8")))
print("Part 1. Curating the helpdesk tickets")
texts = [r["text"] for r in rows]
exact = len(set(texts))
templ = Counter(norm(t) for t in texts)
print(f"tickets {len(rows)}; distinct texts {exact}; distinct templates after masking numbers {len(templ)}")
top = templ.most_common(1)[0]
print(f"exact deduplication removes {len(texts) - exact} tickets; masking numbers and case merges {exact - len(templ)} more texts")
print(f"most repeated template: '{top[0]}' ({top[1]} tickets)")
uniq = list(templ)
pairs = sum(1 for i in range(len(uniq)) for j in range(i + 1, len(uniq)) if jaccard(words(uniq[i]), words(uniq[j])) >= 0.8)
print(f"pairs of distinct templates with word overlap (Jaccard) >= 0.8: {pairs}")
train = [r for r in rows if r["created"] <= CUTOFF]
evalp = [r for r in rows if r["created"] > CUTOFF]
seen = {norm(r["text"]) for r in train}
tr_txt = {r["text"] for r in train}
same = [r for r in evalp if r["text"] in tr_txt]
print(f"evaluation tickets whose exact text occurs in training: {len(same)} ({len({r['text'] for r in same})} distinct texts)")
leak = [r for r in evalp if norm(r["text"]) in seen]
print(f"training period {len(train)} tickets, evaluation period {len(evalp)} tickets")
print(f"evaluation tickets whose template occurs in training: {len(leak)} ({len(leak) / len(evalp):.1%})")
clean = [r for r in evalp if norm(r["text"]) not in seen]
print(f"evaluation tickets left after exact-template decontamination: {len(clean)}")
for thr in (0.8, 0.7):
    near = [r for r in clean if any(jaccard(words(r["text"]), words(t)) >= thr for t in seen)]
    print(f"  of those, near duplicates of a training template at word overlap >= {thr}: {len(near)}")
print("templates of the remaining tickets: " + "; ".join(sorted({norm(r['text']) for r in clean})))
# families: templates joined when their word overlap is >= 0.7 (connected components)
parent = list(range(len(uniq)))


def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


for i in range(len(uniq)):
    for j in range(i + 1, len(uniq)):
        if jaccard(words(uniq[i]), words(uniq[j])) >= 0.7:
            parent[find(i)] = find(j)
fam = {t: find(i) for i, t in enumerate(uniq)}
fams = sorted(set(fam.values()))
print(f"template families at word overlap >= 0.7: {len(fams)}")
order = fams[:]
gs = Rng(3304)
for i in range(len(order) - 1, 0, -1):
    j = gs.index(i + 1)
    order[i], order[j] = order[j], order[i]
dedup = {}
for r in rows:
    dedup.setdefault(r["text"], r)
held, n_held = set(), 0
for f in order:
    if n_held >= 0.2 * len(dedup):  # stop once at least a fifth is held out
        break
    held.add(f)
    n_held += sum(1 for t in dedup if fam[norm(t)] == f)
tr_s = [t for t in dedup if fam[norm(t)] not in held]
ev_s = [t for t in dedup if fam[norm(t)] in held]
cross = max(jaccard(words(a_), words(b_)) for a_ in ev_s for b_ in tr_s)
print(f"curated split (exact duplicates removed, whole families held out): training {len(tr_s)} texts, "
      f"evaluation {len(ev_s)} texts in {len(held)} families; largest word overlap across the split {cross:.2f}")
print("queues of the held-out texts: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(dedup[t]["queue"] for t in ev_s).items())))
# stratified: hold out about 20% of each queue's texts, whole families at a time
fam_q = {f: Counter(dedup[t]["queue"] for t in dedup if fam[norm(t)] == f).most_common(1)[0][0] for f in fams}
held2 = set()
for q in sorted(set(fam_q.values())):
    total_q = sum(1 for t in dedup if dedup[t]["queue"] == q)
    got = 0
    for f in order:
        if fam_q[f] == q and got < 0.2 * total_q:
            held2.add(f)
            got += sum(1 for t in dedup if fam[norm(t)] == f)
tr2 = [t for t in dedup if fam[norm(t)] not in held2]
ev2 = [t for t in dedup if fam[norm(t)] in held2]
cross2 = max(jaccard(words(a_), words(b_)) for a_ in ev2 for b_ in tr2)
print(f"stratified by queue: training {len(tr2)} texts, evaluation {len(ev2)} texts in {len(held2)} families; "
      f"largest word overlap across the split {cross2:.2f}")
qa = Counter(dedup[t]["queue"] for t in dedup)
qe = Counter(dedup[t]["queue"] for t in ev2)
print("queues of the held-out texts: " + ", ".join(f"{k} {v}" for k, v in sorted(qe.items())))
print("held-out share of each queue: " + ", ".join(f"{k} {qe[k]}/{qa[k]} ({qe[k] / qa[k]:.0%})" for k in sorted(qa))
      + f"; overall {len(ev2)}/{len(dedup)} ({len(ev2) / len(dedup):.1%})")
q_all = Counter(r["queue"] for r in evalp)
print("queues in the evaluation period: " + ", ".join(f"{k} {v}" for k, v in sorted(q_all.items())))
ev = json.load(open(SP.volume(2) / "ch14" / "workbench" / "eval14.json", encoding="utf-8"))
qs = [q["question"] for q in ev["questions"]]
best = max(jaccard(words(t), words(q)) for t in uniq for q in qs)
hits = sum(1 for t in uniq if any(jaccard(words(t), words(q)) >= 0.5 for q in qs))
print(f"check against the Volume II evaluation set ({len(qs)} questions): templates with word overlap >= 0.5: {hits}; "
      f"largest overlap {best:.2f}")

print("\nPart 2. Collapse of a Gaussian refitted on its own samples (Shumailov et al. 2024)")
M, GENS, RUNS = 100, 500, 100
g = Rng(3301)
logv = {False: np.zeros((RUNS, GENS + 1)), True: np.zeros((RUNS, GENS + 1))}
for run in range(RUNS):
    for mix in (False, True):
        mu, sd = 0.0, 1.0
        for gen in range(GENS):
            k_real = M // 10 if mix else 0
            x = [g.normal(mu, sd) for _ in range(M - k_real)] + [g.normal(0.0, 1.0) for _ in range(k_real)]
            mu = sum(x) / M
            sd = math.sqrt(sum((v - mu) ** 2 for v in x) / (M - 1))
            logv[mix][run, gen + 1] = math.log(sd * sd)
k = M - 1
drift = float(digamma(k / 2) + math.log(2 / k))
print(f"{RUNS} runs, {M} samples per generation, unbiased mean and variance refitted each generation")
print(f"theory: E[log of the variance ratio per generation] = psi({k}/2) + log(2/{k}) = {drift:.6f}")
print("generation   own samples: mean var   median var   geometric mean   theory exp(n*drift)   10% real data: median var")
for gen in (0, 10, 50, 100, 200, 500):
    a = logv[False][:, gen]
    b = logv[True][:, gen]
    print(f"{gen:>10}   {np.mean(np.exp(a)):>21.4f}   {np.exp(np.median(a)):>10.4f}   {np.exp(a.mean()):>14.4f}   "
          f"{math.exp(gen * drift):>19.4f}   {np.exp(np.median(b)):>25.4f}")
below = int(np.sum(np.exp(logv[False][:, GENS]) < 0.1))
print(f"runs whose variance fell below 0.1 by generation {GENS}: {below} of {RUNS}")

print("\nPart 3. Loss of the tails in a discrete distribution refitted on its own samples")
V, Mdisc = 1000, 2000
p0 = 1.0 / np.arange(1, V + 1)
p0 /= p0.sum()
g = Rng(3303)
p = p0.copy()
tail = np.arange(V) >= 100
print(f"{V} values, Zipf frequencies; each generation draws {Mdisc} samples and refits the frequencies")
print("generation   values with nonzero probability   true mass of those values   original mass of the 900 rarest kept")
for gen in range(0, 21):
    if gen in (0, 1, 2, 5, 10, 20):
        alive = p > 0
        print(f"{gen:>10}   {int(alive.sum()):>31}   {p0[alive].sum():>25.3f}   {p0[alive & tail].sum():>36.3f}")
    cdf = np.cumsum(p)
    idx = np.searchsorted(cdf, np.array([g.uniform() for _ in range(Mdisc)]) * cdf[-1], side="right").clip(0, V - 1)
    p = np.bincount(idx, minlength=V) / Mdisc

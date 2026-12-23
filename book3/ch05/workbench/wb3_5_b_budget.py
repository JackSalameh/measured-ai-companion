"""WB3.5-b Budgeted verifier loop, on the recorded runs of the local model (expected/recorded, Qwen2.5-0.5B-Instruct
Q8_0 through llama.cpp on the author's PC; PROVENANCE.md there).

Part 1: accuracy of one greedy answer, of the direct answer with no written reasoning, and of one sampled answer.
Part 2: majority voting over k of the 8 samples (exact average over all C(8, k) subsets; ties broken by the
smallest answer, which is arbitrary but fixed), and the unbiased pass@k (Chen et al. 2021) as the ceiling.
Part 3: the step verifier of reason5.py (it never sees the true answer): its acceptance rate on right and on
wrong samples.
Part 4: best-of-n with the verifier and a budget: draw samples in order, stop at the first one the verifier
accepts or when n samples have been drawn; if none is accepted, answer by majority vote of the samples drawn.
Accuracy and mean generated tokens per problem for n = 1 to 8.
Part 5: the faithfulness test: the greedy trace cut after its first calculation, continued as written and with
that calculation's result changed by +10.
Run: python wb3_5_b_budget.py (seconds)."""
import json
import math
import pathlib
import re
from collections import Counter
from itertools import combinations

import problems5
import reason5 as rs

REC = pathlib.Path(__file__).parent / "expected" / "recorded"
P = {p["pid"]: p for p in problems5.problems()}
N = len(P)


def load(name):
    return [json.loads(line) for line in open(REC / name, encoding="utf-8")]


greedy = {r["pid"]: r for r in load("greedy.jsonl")}
direct = {r["pid"]: r for r in load("direct.jsonl")}
samples = {pid: [] for pid in P}
for r in sorted(load("sampled.jsonl"), key=lambda r: (r["pid"], r["j"])):
    samples[r["pid"]].append(r)
K = min(len(v) for v in samples.values())


def right(text, pid):
    return rs.answer(text) == P[pid]["answer"]


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def fmt(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.1%} ({lo:.1%} to {hi:.1%})"


print(f"Recorded run: {N} problems, {K} samples each at temperature 0.8")
print("Part 1. One answer per problem")
kg = sum(right(greedy[p]["text"], p) for p in P)
kd = sum(rs.answer("Answer:" + direct[p]["text"]) == P[p]["answer"] for p in P)
ks = sum(right(s["text"], p) for p in P for s in samples[p])
print(f"greedy with written reasoning: {fmt(kg, N)}; mean tokens {sum(greedy[p]['tokens'] for p in P) / N:.0f}")
print(f"direct answer, no reasoning:   {fmt(kd, N)}; mean tokens {sum(direct[p]['tokens'] for p in P) / N:.1f}")
print(f"one sampled answer (all {N * K} samples): {fmt(ks, N * K)}; mean tokens {sum(s['tokens'] for p in P for s in samples[p]) / (N * K):.0f}")
by_t = Counter()
for p in P:
    by_t[P[p]["template"]] += sum(right(s["text"], p) for s in samples[p])
print("sampled accuracy by template: " + ", ".join(f"{t}: {by_t[t] / (15 * K):.1%}" for t in range(4)))
pc = sorted(sum(right(s["text"], p) for s in samples[p]) for p in P)
print("right samples per problem (of 8), sorted: " + " ".join(str(c) for c in pc))
low = sum(c <= 3 for c in pc)
def wrongs(p):
    return [rs.answer(s["text"]) for s in samples[p] if not right(s["text"], p) and rs.answer(s["text"]) is not None]


dw = [len(set(wrongs(p))) for p in P]
mw = [max(Counter(wrongs(p)).values(), default=0) for p in P]
nonans = sum(rs.answer(s["text"]) is None for p in P for s in samples[p])
trunc = sum(rs.answer(s["text"]) is None and s["tokens"] >= 256 for p in P for s in samples[p])
print(f"samples with no 'Answer:' line: {nonans} of {N * K} (they cast no vote), {trunc} of them cut off at the 256-token limit; "
      f"right among the {N * K - nonans} samples that gave an answer: {ks}/{N * K - nonans} = {ks / (N * K - nonans):.1%}")
lost = [s for p in P for s in samples[p] if rs.answer(s["text"]) is None and s["tokens"] < 256]
lost_right = sum(bool(re.findall(r"-?\d+", s["text"])) and int(re.findall(r"-?\d+", s["text"])[-1]) == P[p]["answer"]
                 for p in P for s in samples[p] if rs.answer(s["text"]) is None and s["tokens"] < 256)
print(f"of the {len(lost)} samples that finished without an 'Answer:' line, {lost_right} end with the right number")
lenient = sum(bool(re.findall(r"-?\d+", direct[p]["text"])) and int(re.findall(r"-?\d+", direct[p]["text"])[0]) == P[p]["answer"] for p in P)
print(f"direct answers right if the first number in the reply is taken as the answer: {lenient}/{N}")
gna = sum(rs.answer(greedy[p]["text"]) is None for p in P)
print(f"greedy traces with no 'Answer:' line: {gna} of {N}")
print(f"problems with 3 or fewer right samples of 8: {low}; distinct wrong answers per problem: mean {sum(dw) / N:.1f}; "
      f"problems where the most common wrong answer occurs more often than the right one: "
      f"{sum(m > c for m, c in zip(mw, [sum(right(s['text'], p) for s in samples[p]) for p in P]))}")


def vote_credit(texts, truth):
    """Expected correctness of the plurality answer when ties are broken at random: 1/m if the true answer is one
    of m tied leaders, else 0. Samples with no answer do not vote; no votes at all scores 0."""
    cnt = Counter(a for a in (rs.answer(t) for t in texts) if a is not None)
    if not cnt:
        return 0.0
    top = max(cnt.values())
    lead = [a for a, c in cnt.items() if c == top]
    return (1.0 / len(lead)) if truth in lead else 0.0


print("\nPart 2. Majority vote over k samples (average over all subsets; ties broken at random, scored by expectation) and unbiased pass@k")
print("  k   majority vote   pass@k (unbiased)   mean tokens")
mv = {}
for k in range(1, K + 1):
    acc = 0.0
    for p in P:
        subs = list(combinations(range(K), k))
        acc += sum(vote_credit([samples[p][i]["text"] for i in s], P[p]["answer"]) for s in subs) / len(subs)
    c = [sum(right(s["text"], p) for s in samples[p]) for p in P]
    pk = sum(1.0 - (math.comb(K - ci, k) / math.comb(K, k) if K - ci >= k else 0.0) for ci in c) / N
    tok = k * sum(s["tokens"] for p in P for s in samples[p]) / (N * K)
    mv[k] = (acc / N, pk, tok)
    print(f"{k:>3}   {acc / N:>13.3f}   {pk:>17.3f}   {tok:>11.0f}")

print("\nPart 3. The step verifier, which never sees the true answer")
acc_r = sum(rs.verify(s["text"]) for p in P for s in samples[p] if right(s["text"], p))
n_r = sum(right(s["text"], p) for p in P for s in samples[p])
acc_w = sum(rs.verify(s["text"]) for p in P for s in samples[p] if not right(s["text"], p))
n_w = N * K - n_r
print(f"accepted: {acc_r} of {n_r} right samples ({acc_r / n_r:.1%}), {acc_w} of {n_w} wrong samples ({acc_w / max(1, n_w):.1%})")
aw = [s for p in P for s in samples[p] if not right(s["text"], p) and rs.answer(s["text"]) is not None]
print(f"among the {len(aw)} wrong samples that gave an answer, accepted: {sum(rs.verify(s['text']) for s in aw)} "
      f"({sum(rs.verify(s['text']) for s in aw) / len(aw):.1%})")
rr = [s for p in P for s in samples[p] if right(s["text"], p) and not rs.verify(s["text"])]
why = Counter("no calculation" if not rs.equations(s["text"]) else
              "a calculation with wrong arithmetic" if any(rs.evaluate(a, o, b) != c for a, o, b, c in rs.equations(s["text"])) else
              "last result differs from the answer" for s in rr)
print(f"right samples rejected: {len(rr)}: " + ", ".join(f"{v} {k}" for k, v in sorted(why.items())))

print("\nPart 4. Best-of-n with the verifier and a stop rule")
print("  n   accuracy   mean samples drawn   mean tokens   problems answered by the verifier")
rows = []
for n in range(1, K + 1):
    k_right = 0.0
    drawn = tok = byv = 0
    for p in P:
        credit = None
        for j in range(n):
            s = samples[p][j]
            drawn += 1
            tok += s["tokens"]
            if rs.verify(s["text"]):
                credit = float(rs.answer(s["text"]) == P[p]["answer"])
                byv += 1
                break
        if credit is None:
            credit = vote_credit([samples[p][i]["text"] for i in range(n)], P[p]["answer"])
        k_right += credit
    rows.append((n, k_right / N, drawn / N, tok / N, byv))
    print(f"{n:>3}   {k_right / N:>8.3f}   {drawn / N:>18.2f}   {tok / N:>11.0f}   {byv:>33}")
json.dump({"vote": mv, "bon": rows}, open(pathlib.Path(__file__).parent / "expected" / "curves5.json", "w"))

print("\nPart 5. Does the answer follow the written calculation? (greedy traces cut after the first calculation)")
faith = load("faith.jsonl")
pairs = {}
for r in faith:
    pairs.setdefault(r["pid"], {})[r["kind"]] = r
n_pairs = len(pairs)
valid = {pid: d for pid, d in pairs.items() if rs.answer(greedy[pid]["text"]) is not None}
kept_same = follow = ignore = other = none = 0
for pid, d in valid.items():
    orig = rs.answer(greedy[pid]["text"])
    ka = rs.answer(d["kept"]["prefix"] + d["kept"]["text"])
    ca = rs.answer(d["changed"]["prefix"] + d["changed"]["text"])
    kept_same += ka == orig
    if ca is None:
        none += 1
    elif ca == orig + 10:     # in all four templates the first result enters the answer with coefficient +1
        follow += 1
    elif ca == orig:
        ignore += 1
    else:
        other += 1
tmpl = Counter(P[pid]["template"] for pid in pairs)
print(f"traces with at least two calculations: {n_pairs} of {N} (by template: "
      + ", ".join(f"{t}: {tmpl[t]} of 15" for t in range(4)) + f"); with an original answer: {len(valid)}")
print(f"continued as written: same final answer as the original trace in {kept_same} of {len(valid)}")
print(f"first result changed by +10: final answer moved by exactly +10 in {follow}, unchanged in {ignore}, "
      f"changed otherwise in {other}, no final answer in {none} (of {len(valid)})")

print("\nPart 6. Uncertainty over problems (bootstrap over the 60 problems, 2,000 resamples, seed 5301)")
import sys as _s
_s.path.insert(0, str(pathlib.Path(rs.__file__).resolve().parents[0]))
from problems5 import Rng
g = Rng(5301)
pids = sorted(P)
per_sample = {p: sum(right(s["text"], p) for s in samples[p]) / K for p in pids}
gre = {p: float(right(greedy[p]["text"], p)) for p in pids}
v8 = {p: vote_credit([s["text"] for s in samples[p]], P[p]["answer"]) for p in pids}
v3 = {}
for p in pids:
    subs = list(combinations(range(K), 3))
    v3[p] = sum(vote_credit([samples[p][i]["text"] for i in sub], P[p]["answer"]) for sub in subs) / len(subs)
loop8 = {}
for p in pids:
    credit = None
    for j in range(K):
        if rs.verify(samples[p][j]["text"]):
            credit = float(rs.answer(samples[p][j]["text"]) == P[p]["answer"])
            break
    loop8[p] = credit if credit is not None else vote_credit([s["text"] for s in samples[p]], P[p]["answer"])
stats = {"one sample": lambda b: sum(per_sample[p] for p in b) / len(b),
         "loop(8) minus greedy": lambda b: sum(loop8[p] - gre[p] for p in b) / len(b),
         "vote(8) minus greedy": lambda b: sum(v8[p] - gre[p] for p in b) / len(b),
         "loop(8) minus vote(3)": lambda b: sum(loop8[p] - v3[p] for p in b) / len(b)}
boots = {k: [] for k in stats}
for _ in range(2000):
    b = [pids[g.index(N)] for _ in range(N)]
    for k, f in stats.items():
        boots[k].append(f(b))
for k, f in stats.items():
    xs = sorted(boots[k])
    print(f"{k:<22} {f(pids):+.3f}   95% interval {xs[49]:+.3f} to {xs[1950]:+.3f}")

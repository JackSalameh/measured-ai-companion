"""WB3.8-c: two hallucination detectors compared on recorded answers (Volume III, chapter 8).

Data: the 480 sampled answers of chapter 5 (Qwen2.5-0.5B-Instruct, 60 arithmetic word problems with known
answers, 8 samples each at temperature 0.8 and top-p 0.95, recorded on the author's PC). An item is a sample that states a
final answer; it is "wrong" when that answer differs from the true one. Detectors, neither of which sees
the true answer:
  consistency: the share of the problem's other answered samples that give the same answer
               (exact match of integers; a simplified form of the sampling-consistency idea of
               SelfCheckGPT); flag when below 0.5; a sample whose problem has no other answered
               sample has no consistency score and is left out;
  step check:  chapter 5's step verifier (every "a op b = c" in the text is right and the final answer
               equals the last result); flag when it fails.
Intervals: Wilson (items treated as independent) and a bootstrap over the 60 problems (items grouped)."""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
CH05 = HERE.parents[1] / "ch05" / "workbench"
sys.path.insert(0, str(CH05))
import reason5 as R  # noqa: E402


def wilson(k, n, z=1.959964):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def items():
    truth = {p["pid"]: p["answer"] for p in json.load(open(CH05 / "problems5.json"))}
    by = {}
    for line in open(CH05 / "expected" / "recorded" / "sampled.jsonl", encoding="utf-8"):
        r = json.loads(line)
        by.setdefault(r["pid"], []).append(r["text"])
    rows, unanswered, alone = [], 0, 0
    for pid in sorted(by):
        texts = by[pid]
        ans = [R.answer(t) for t in texts]
        for i, t in enumerate(texts):
            if ans[i] is None:
                unanswered += 1
                continue
            others = [a for j, a in enumerate(ans) if j != i and a is not None]
            if not others:                  # no other answered sample: consistency is undefined, item left out
                alone += 1
                continue
            agree = sum(a == ans[i] for a in others) / len(others)
            rows.append((pid, ans[i] != truth[pid], agree, not R.verify(t)))
    return rows, unanswered, alone, len(by), sum(len(v) for v in by.values())


def rates(rows, flag):
    w = [flag(r) for r in rows if r[1]]
    c = [flag(r) for r in rows if not r[1]]
    return sum(w), len(w), sum(c), len(c)


def auroc(rows):
    pos = [1 - r[2] for r in rows if r[1]]
    neg = [1 - r[2] for r in rows if not r[1]]
    s = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return s / (len(pos) * len(neg))


def main():
    rows, una, alone, nprob, nsamp = items()
    nw = sum(r[1] for r in rows)
    print(f"WB3.8-c: {nsamp} recorded samples of {nprob} problems; {len(rows) + alone} state a final answer "
          f"({una} do not); {alone} are the only answered sample of their problem and are left out; "
          f"{nw} of the remaining {len(rows)} answers are wrong")
    dets = (("consistency < 0.5", lambda r: r[2] < 0.5), ("step check fails", lambda r: r[3]),
            ("either flags", lambda r: r[2] < 0.5 or r[3]), ("both flag", lambda r: r[2] < 0.5 and r[3]))
    g = np.random.default_rng(8301)
    pids = sorted({r[0] for r in rows})
    print(f"  items come from {len(pids)} problems")
    groups = {p: [r for r in rows if r[0] == p] for p in pids}
    print(f"\n  {'detector':<20}{'wrong answers caught':>24}{'Wilson 95%':>16}{'by problem':>16}"
          f"{'right answers flagged':>26}{'Wilson 95%':>16}{'by problem':>16}")
    for name, f in dets:
        tp, P, fp, Nn = rates(rows, f)
        bt, bf = [], []
        for _ in range(4000):
            samp = [r for p in g.choice(pids, len(pids)) for r in groups[p]]
            a, b_, c, d = rates(samp, f)
            if b_ and d:
                bt.append(a / b_)
                bf.append(c / d)
        wl, wh = wilson(tp, P)
        fl, fh = wilson(fp, Nn)
        print(f"  {name:<20}{f'{tp} of {P} ({tp / P:.3f})':>24}{f'{wl:.3f}-{wh:.3f}':>16}"
              f"{f'{np.quantile(bt, .025):.3f}-{np.quantile(bt, .975):.3f}':>16}"
              f"{f'{fp} of {Nn} ({fp / Nn:.3f})':>26}{f'{fl:.3f}-{fh:.3f}':>16}"
              f"{f'{np.quantile(bf, .025):.3f}-{np.quantile(bf, .975):.3f}':>16}")
    print(f"\n  consistency as a score (1 - agreement), area under the ROC curve: {auroc(rows):.3f}")
    cons_wrong = [r for r in rows if r[1] and r[2] >= 0.5]
    print(f"  wrong answers that agree with at least half of the other samples: {len(cons_wrong)}")
    maj_wrong = 0
    for p in pids:
        a = [r for r in groups[p]]
        if a and sum(r[1] for r in a) > len(a) / 2:
            maj_wrong += 1
    print(f"  problems where most answered samples are wrong: {maj_wrong} of {len(pids)}")
    flagged_right = [r for r in rows if not r[1] and r[2] < 0.5]
    print(f"  right answers flagged by consistency: {len(flagged_right)}, from "
          f"{len({r[0] for r in flagged_right})} problems; their mean agreement {np.mean([r[2] for r in flagged_right]):.3f}")


if __name__ == "__main__":
    main()

"""Five answering systems scored per problem on the recorded run of Volume III chapter 5 (60 arithmetic word
problems, Qwen2.5-0.5B-Instruct on the author's PC; ../../ch05/workbench/expected/recorded). The systems reuse
chapter 5's rules: answer extraction and the step verifier of reason5.py, and plurality voting with ties broken
at random and scored by expectation."""
import json
import pathlib
import sys
from collections import Counter
from itertools import combinations

CH5 = pathlib.Path(__file__).resolve().parents[2] / "ch05" / "workbench"
sys.path.insert(0, str(CH5))
import problems5  # noqa: E402
import reason5 as rs  # noqa: E402

REC = CH5 / "expected" / "recorded"
P = {p["pid"]: p for p in problems5.problems()}


def _load(name):
    return [json.loads(line) for line in open(REC / name, encoding="utf-8")]


def vote_credit(texts, truth):
    cnt = Counter(a for a in (rs.answer(t) for t in texts) if a is not None)
    if not cnt:
        return 0.0
    top = max(cnt.values())
    lead = [a for a, c in cnt.items() if c == top]
    return (1.0 / len(lead)) if truth in lead else 0.0


def systems():
    """Return (pids, templates, {name: [score per problem]}, samples) with scores in [0, 1]."""
    greedy = {r["pid"]: r for r in _load("greedy.jsonl")}
    samples = {pid: [] for pid in P}
    for r in sorted(_load("sampled.jsonl"), key=lambda r: (r["pid"], r["j"])):
        samples[r["pid"]].append(r)
    pids = sorted(P)
    out = {"greedy": [], "one sample": [], "vote of 3": [], "vote of 8": [], "verifier, up to 8": []}
    for p in pids:
        t = P[p]["answer"]
        out["greedy"].append(float(rs.answer(greedy[p]["text"]) == t))
        out["one sample"].append(float(rs.answer(samples[p][0]["text"]) == t))
        subs = list(combinations(range(8), 3))
        out["vote of 3"].append(sum(vote_credit([samples[p][i]["text"] for i in s], t) for s in subs) / len(subs))
        out["vote of 8"].append(vote_credit([s["text"] for s in samples[p]], t))
        credit = None
        for j in range(8):
            if rs.verify(samples[p][j]["text"]):
                credit = float(rs.answer(samples[p][j]["text"]) == t)
                break
        out["verifier, up to 8"].append(credit if credit is not None
                                        else vote_credit([s["text"] for s in samples[p]], t))
    templ = [P[p]["template"] for p in pids]
    sample_right = [(p, float(rs.answer(s["text"]) == P[p]["answer"])) for p in pids for s in samples[p]]
    return pids, templ, out, sample_right

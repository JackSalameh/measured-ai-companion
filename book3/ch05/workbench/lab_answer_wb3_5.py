"""Answer to the lab of chapter 5 (Volume III): pass@k on the recorded samples with both estimators, from all 8
samples per problem and from the first 4 only."""
import json
import math
import pathlib

import problems5
import reason5 as rs

REC = pathlib.Path(__file__).parent / "expected" / "recorded"
P = {p["pid"]: p for p in problems5.problems()}
S = {p: [] for p in P}
for r in sorted(map(json.loads, open(REC / "sampled.jsonl", encoding="utf-8")), key=lambda r: (r["pid"], r["j"])):
    S[r["pid"]].append(rs.answer(r["text"]) == P[r["pid"]]["answer"])


def unb(n, c, k):
    return 1.0 if n - c < k else 1.0 - math.comb(n - c, k) / math.comb(n, k)


print("  k   unbiased, n=8   plug-in, n=8   unbiased, n=4   plug-in, n=4")
for k in range(1, 9):
    row = []
    for n in (8, 4):
        cs = [sum(v[:n]) for v in S.values()]
        u = sum(unb(n, c, k) for c in cs) / len(cs) if k <= n else float("nan")
        g = sum(1 - (1 - c / n) ** k for c in cs) / len(cs)
        row += [u, g]
    print(f"{k:>3}   {row[0]:>13.3f}   {row[1]:>12.3f}   " + (f"{row[2]:>13.3f}" if k <= 4 else f"{'-':>13}") + f"   {row[3]:>12.3f}")

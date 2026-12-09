"""WB2.14-b  Regression gate, on replay: the answer prompt of chapter 10 (old) against a changed prompt (new), on the
same 36 questions with the same retrieved context, scored by chapter 10's rule (the planted fact appears and no other
value with the same unit contradicts it). Reported: accuracy of each prompt on the dev and held-out halves and in
total, the paired table, the exact McNemar test, a paired bootstrap interval for the difference, the gate decision
and the number of questions an evaluation set would need for a given interval width.

Gate rule (stated before the run, applied to all 36 questions): PASS if the lower end of the 95% interval of
(new - old) is above -0.05; FAIL if its upper end is below 0; otherwise HOLD (the set is too small to decide). The
dev and held-out halves are shown with the decision the same rule would give on each, to show how much 18 questions
can swing.
Run: python wb2_14_b_gate.py
"""
import json
import math
import pathlib
import random
import sys

HERE = pathlib.Path(__file__).parent
CH10 = HERE.parents[1] / "ch10" / "workbench"
sys.path.insert(0, str(CH10))
import wb2_10_b_citations as c10  # noqa: E402

OLD = CH10 / "expected" / "recorded" / "run10_answer_hybrid.jsonl"
NEW = HERE / "expected" / "recorded" / "run14_answer.jsonl"
MARGIN, B, SEED = 0.05, 10000, 1401


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def scores():
    data = json.loads((HERE / "eval14.json").read_text(encoding="utf-8"))
    qs = {q["qid"]: q for q in data["questions"]}
    by = {ch["id"]: ch for ch in data["chunks"]}
    out = {}
    for name, path in (("old", OLD), ("new", NEW)):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                a = json.loads(line)
                out.setdefault(name, {})[a["qid"]] = int(c10.judge(a, qs[a["qid"]], by)["correct"])
    return qs, out


def boot(old, new, ids):
    rng = random.Random(SEED)
    diffs = []
    for _ in range(B):
        s = [rng.choice(ids) for _ in ids]
        diffs.append(sum(new[i] - old[i] for i in s) / len(s))
    diffs.sort()
    return diffs[int(0.025 * B)], diffs[int(0.975 * B) - 1]


def decide(lo, hi):
    return "PASS" if lo > -MARGIN else ("FAIL" if hi < 0 else "HOLD")


def main():
    qs, s = scores()
    old, new = s["old"], s["new"]
    print(f"WB2.14-b  Regression gate: {len(qs)} questions; old prompt = chapter 10, new prompt = run14; margin {MARGIN}")
    for label, ids in (("dev", [q for q in qs if qs[q]["split"] == "dev"]), ("held-out", [q for q in qs if qs[q]["split"] == "held-out"]),
                       ("all", list(qs))):
        o, nw = sum(old[i] for i in ids), sum(new[i] for i in ids)
        b = sum(new[i] and not old[i] for i in ids)
        c = sum(old[i] and not new[i] for i in ids)
        lo, hi = boot(old, new, ids)
        print(f"   {label:<8} n {len(ids)}: old {o}/{len(ids)}, new {nw}/{len(ids)}; right only with new {b}, only with old {c};"
              f" McNemar p = {mcnemar(b, c):.3f}; difference {(nw - o) / len(ids):+.3f}, bootstrap 95% [{lo:+.3f}, {hi:+.3f}];"
              f" {'gate' if label == 'all' else 'rule on this half alone'} {decide(lo, hi)}")
    lost = sorted(i for i in qs if old[i] and not new[i])
    gained = sorted(i for i in qs if new[i] and not old[i])
    rows_new = {json.loads(x)["qid"]: json.loads(x)["text"] for x in NEW.read_text(encoding="utf-8").splitlines() if x.strip()}
    print("   questions lost by the new prompt: " + ", ".join(f"{i} ({qs[i]['fact']}; new answer: {rows_new[i][:60]})" for i in lost))
    print("   questions gained by the new prompt: " + ", ".join(gained))
    for t in ("lexical", "paraphrase", "identifier"):
        ids = [q for q in qs if qs[q]["type"] == t]
        print(f"   {t:<10} old {sum(old[i] for i in ids)}/{len(ids)}, new {sum(new[i] for i in ids)}/{len(ids)}")
    rows = [json.loads(x) for x in NEW.read_text(encoding="utf-8").splitlines() if x.strip()]
    print(f"   new prompt: mean prompt tokens {sum(r['prompt_tokens'] for r in rows) / len(rows):.0f}, mean answer tokens"
          f" {sum(r['completion_tokens'] for r in rows) / len(rows):.1f}")
    z = 1.959964
    print("sizing: questions for a 95% interval of half-width h around an accuracy near 0.5: "
          + ", ".join(f"h = {h}: {math.ceil(z * z * 0.25 / h / h)}" for h in (0.10, 0.05, 0.02)))
    d = (sum(new[i] != old[i] for i in qs)) / len(qs)
    print(f"sizing of the paired difference with the observed share of changed answers d = {d:.3f}: "
          + ", ".join(f"h = {h}: {math.ceil(z * z * d / h / h)}" for h in (0.10, 0.05)))


if __name__ == "__main__":
    main()

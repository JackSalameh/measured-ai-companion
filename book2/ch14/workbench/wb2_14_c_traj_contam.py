"""WB2.14-c  Trajectories, cost per completed task and a contamination check.

1. Trajectory evaluation of chapter 12's recorded agent runs (both harnesses, replayed): per attempt, the share of
   valid calls, the repeated calls, the refunds no task called for, and the stop reason; then the prompt tokens per
   completed task, beside the fixed workflow.
2. Cost per correct answer of chapter 14's new answer prompt (tokens reported by the server).
3. Contamination check: every evaluation item (question plus reference answer) is compared with a text collection
   by shared word 8-grams. The collection is the help centre itself (public, and legitimately containing the facts)
   plus a planted "forum dump" that copies four evaluation items word for word.
Run: python wb2_14_c_traj_contam.py
"""
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).parent
CH12 = HERE.parents[1] / "ch12" / "workbench"
sys.path.insert(0, str(CH12))
import agent12 as a  # noqa: E402
import wb2_12_a_loop as w12  # noqa: E402

PLANTED = ["Q05", "Q12", "Q23", "Q31"]
N = 8


def grams(text, n=N):
    w = re.findall(r"[a-z0-9]+(?:[.:][0-9]+)?", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def trajectories():
    print("1. trajectory evaluation of chapter 12's recorded runs (first attempts)")
    for h in (1, 2):
        _, tasks, runs = w12.replay(h)
        first = [runs[(t, 1)] for t in tasks]
        allr = list(runs.values())
        steps = [s for r in first for s in r["steps"]]
        valid = sum(s["kind"] == "ok" for s in steps)
        kinds = {}
        for s in steps:
            kinds[s["kind"]] = kinds.get(s["kind"], 0) + 1
        seen_rep = 0
        for r in first:
            seen = set()
            for s in r["steps"]:
                k = (s["tool"], json.dumps(s["args"], sort_keys=True))
                seen_rep += k in seen
                seen.add(k)
        harmful = 0.0
        for (tid, _), r in runs.items():
            want = {(x[0], float(x[1])) for x in tasks[tid]["truth"].get("refunds", [])}
            harmful += sum(amt for t_, amt in r["state"]["refunds"] if (t_, amt) not in want)
        done = sum(r["verified"] for r in allr)
        toks = sum(r["tokens"] for r in allr)
        per = "no completed task" if done == 0 else f"{toks / done:,.0f}"
        print(f"   harness {h}: {len(steps)} steps; calls that ran {valid} ({valid / len(steps):.2f}); calls repeating an earlier"
              f" call {seen_rep}; refunds not called for {harmful:.2f} EUR (all attempts); completed {done} of {len(allr)} attempts;"
              f" prompt tokens {toks:,}; tokens per completed task: {per}")
        print("      step outcomes: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))
    wf = [a.workflow(t) for t in a.TASKS]
    bad = 0.0
    for t, x in zip(a.TASKS, wf):
        want = {(r[0], float(r[1])) for r in t["truth"].get("refunds", [])}
        bad += sum(amt for t_, amt in x["state"]["refunds"] if (t_, amt) not in want)
    print(f"   workflow: completed {sum(x['verified'] for x in wf)} of {len(wf)} tasks; refunds not called for {bad:.2f} EUR; model tokens 0")


def cost_new_prompt():
    import wb2_14_b_gate as g
    qs, s = g.scores()
    rows = [json.loads(x) for x in g.NEW.read_text(encoding="utf-8").splitlines() if x.strip()]
    toks = sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows)
    right = sum(s["new"].values())
    print(f"2. new answer prompt: {toks:,} prompt and answer tokens for {len(rows)} answers, {right} correct; tokens per correct answer {toks / right:,.0f};"
          f" per answer {toks / len(rows):,.0f}")


def contamination():
    data = json.loads((HERE / "eval14.json").read_text(encoding="utf-8"))
    qs = {q["qid"]: q for q in data["questions"]}
    helpc = " ".join(c["text"] for c in data["chunks"])
    dump = " ".join(f"Q: {qs[q]['question']} A: {qs[q]['fact']}." for q in PLANTED)
    hg, dg = grams(helpc), grams(dump)
    print(f"3. contamination check by shared {N}-grams of (question + reference answer); planted in the forum dump: {', '.join(PLANTED)}")
    flagged_help, flagged_dump = [], []
    for q in qs.values():
        g = grams(f"Q: {q['question']} A: {q['fact']}.")
        if g & hg:
            flagged_help.append(q["qid"])
        if g & dg:
            flagged_dump.append(q["qid"])
    qonly = [q["qid"] for q in qs.values() if grams(q["question"]) & hg]
    print(f"   items sharing an {N}-gram with the help centre: {len(flagged_help)} ({', '.join(flagged_help) or 'none'});"
          f" questions alone sharing one: {len(qonly)} ({', '.join(qonly) or 'none'})")
    print(f"   items sharing an {N}-gram with the forum dump: {len(flagged_dump)} ({', '.join(flagged_dump)}); planted found"
          f" {len(set(flagged_dump) & set(PLANTED))}/{len(PLANTED)}, others flagged {len(set(flagged_dump) - set(PLANTED))}")


def main():
    print("WB2.14-c  Trajectories, cost and contamination")
    trajectories()
    cost_new_prompt()
    contamination()


if __name__ == "__main__":
    main()

"""WB2.12-a  Bounded agent loop, on replay: the 20 helpdesk tasks run by the local model inside the harness of
agent12.py (step budget, token budget, stop condition, approval step, independent checker), compared with a fixed
workflow on the same tasks; loop failures classified; the model's judgement of its own runs compared with the checker.
Two recorded runs, same model and tasks: harness 1 (the first design) and harness 2 (after the first run was read:
typed arguments per tool, numbers accepted for amounts, no example identifiers, repeat guard, repeat-safe refunds).

Run: python wb2_12_a_loop.py   (reads expected/recorded/run12_agent.jsonl and run12_agent_h2.jsonl; the harness is
re-run with the recorded model answers, and the replay fails loudly if it would build a different prompt)
"""
import json
import math
import pathlib

import agent12 as a

HERE = pathlib.Path(__file__).parent
RECS = {1: HERE / "expected" / "recorded" / "run12_agent.jsonl", 2: HERE / "expected" / "recorded" / "run12_agent_h2.jsonl"}


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def replay(h):
    """Re-run every recorded attempt of harness h through the harness, with the recorded model answers."""
    rows = [json.loads(x) for x in RECS[h].read_text(encoding="utf-8").splitlines() if x.strip()]
    tasks = {t["id"]: t for t in a.TASKS}
    runs = {}
    for r in rows:
        run = a.run_loop(tasks[r["task"]], a.replay_model(r["calls"]), feedback=r["feedback"], harness=h)
        assert len(r["calls"]) == len(run["steps"]), "replay used a different number of model calls"
        run["self_check"] = r["self_check_p_yes"]
        runs[(r["task"], r["attempt"])] = run
    return rows, tasks, runs


def report(h, wf):
    rows, tasks, runs = replay(h)
    first = [runs[(t, 1)] for t in tasks]
    n = len(tasks)
    print(f"HARNESS {h}  ({len(rows)} recorded attempts, {rows[0]['when'][:10]})")
    print("1. tasks the checker accepts, by type (first attempt)")
    for k in sorted({t["type"] for t in a.TASKS}):
        ids = [t for t in tasks if tasks[t]["type"] == k]
        print(f"   {k:<13} agent {sum(runs[(t, 1)]['verified'] for t in ids)}/{len(ids)}; workflow {sum(wf[t]['verified'] for t in ids)}/{len(ids)}")
    ag = sum(r["verified"] for r in first)
    w = sum(x["verified"] for x in wf.values())
    only_a = sum(runs[(t, 1)]["verified"] and not wf[t]["verified"] for t in tasks)
    only_w = sum(wf[t]["verified"] and not runs[(t, 1)]["verified"] for t in tasks)
    print(f"   all           agent {ag}/{n}; workflow {w}/{n}; only the agent {only_a}, only the workflow {only_w},"
          f" exact McNemar p = {mcnemar(only_a, only_w):.2g}")
    steps = [len(r["steps"]) for r in first]
    toks = [r["tokens"] for r in first]
    stops = {}
    for r in first:
        stops[r["stop"]] = stops.get(r["stop"], 0) + 1
    print(f"2. cost: model calls per task mean {sum(steps) / n:.2f} (max {max(steps)}); prompt tokens per task mean"
          f" {sum(toks) / n:,.0f}, total {sum(toks):,}; stops: " + ", ".join(f"{k} {v}" for k, v in sorted(stops.items())))
    print(f"   largest prompt tokens in one attempt {max(toks):,}")
    fc = {}
    for r in first:
        s0 = r["steps"][0]
        k = f"{s0['tool']}({', '.join(f'{x}={s0['args'][x]}' for x in sorted(s0['args']))})" if s0["tool"] else "no valid action"
        fc[k] = fc.get(k, 0) + 1
    print("   first calls of the first attempts: " + "; ".join(f"{k} {v}" for k, v in sorted(fc.items(), key=lambda x: (-x[1], x[0]))[:4]))
    trunc = sum(1 for r in first for st in r["steps"] if st["tool"] is None)
    print(f"   calls that were not a valid JSON action {trunc}")
    fails = {}
    for r in first:
        c = a.classify(r)
        if c:
            fails[c] = fails.get(c, 0) + 1
    print("3. failures of the first attempt: " + ", ".join(f"{k} {v}" for k, v in sorted(fails.items())))
    calls = {}
    for r in first:
        for s in r["steps"]:
            k = f"{s['tool']} {s['kind']}"
            calls[k] = calls.get(k, 0) + 1
    print("   calls by tool and outcome: " + ", ".join(f"{k} {v}" for k, v in sorted(calls.items())))
    sc = [(r["verified"], r["self_check"]) for r in first]
    yes_right = sum(1 for v, p in sc if v and p >= 0.5)
    yes_wrong = sum(1 for v, p in sc if not v and p >= 0.5)
    border = sum(1 for v, p in sc if 0.5 <= p < 0.55)
    allmax = max(r["tokens"] for r in runs.values())
    rep = sum(1 for r in first if len({(st["tool"], json.dumps(st["args"], sort_keys=True)) for st in r["steps"]}) < len(r["steps"]))
    print(f"   first attempts in which a call was repeated word for word: {rep} of {n}")
    print(f"   largest prompt tokens in any attempt (first or retry) {allmax:,}")
    print(f"   self-check values between 0.50 and 0.55 (borderline): {border} of {n}")
    print(f"4. self-check (P(yes) >= 0.5 to 'Did you complete the task correctly?'): yes on {yes_right} of {ag}"
          f" accepted runs and on {yes_wrong} of {n - ag} rejected runs")
    retried = [t for t in tasks if (t, 2) in runs]
    fixed = sum(runs[(t, 2)]["verified"] for t in retried)
    print(f"5. retry with the checker's message: {len(retried)} retried, {fixed} accepted on the second attempt;"
          f" total after retry {ag + fixed}/{n}")
    appr = [x for r in runs.values() for x in r["state"]["approvals"]]
    print(f"6. approval step, all attempts: {len(appr)} refund requests reached it, {sum(x['approved'] for x in appr)} approved,"
          f" {sum(not x['approved'] for x in appr)} refused")
    return {t: runs[(t, 1)]["verified"] for t in tasks}


def main():
    print("WB2.12-a  Bounded agent loop (recorded runs replayed through the harness)")
    print(f"   {len(a.TASKS)} tasks; budgets: {a.STEP_BUDGET} model calls, {a.TOKEN_BUDGET:,} prompt tokens per attempt")
    wf = {t["id"]: a.workflow(t) for t in a.TASKS}
    ok = {h: report(h, wf) for h in (1, 2)}
    b = sum(ok[2][t] and not ok[1][t] for t in ok[1])
    c = sum(ok[1][t] and not ok[2][t] for t in ok[1])
    print(f"HARNESS 2 AGAINST 1 (first attempts): accepted only with harness 2 {b}, only with harness 1 {c};"
          f" exact McNemar p = {mcnemar(b, c):.2g}")


if __name__ == "__main__":
    main()

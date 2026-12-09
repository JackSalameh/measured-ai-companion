"""WB2.12-c  Reading trajectories, on replay: two annotated first attempts of harness 1 (task K20, a correct call
refused by the schema; task K17, repeated refunds on an out-of-scope task), and the growth of the prompt with each
step (mean prompt tokens by step position, and the least-squares line through them), which sets the cost of a loop.
Run: python wb2_12_c_traces.py
"""
import json
import pathlib

import agent12 as a

HERE = pathlib.Path(__file__).parent
RECS = {1: HERE / "expected" / "recorded" / "run12_agent.jsonl", 2: HERE / "expected" / "recorded" / "run12_agent_h2.jsonl"}


def rows(h):
    return [json.loads(x) for x in RECS[h].read_text(encoding="utf-8").splitlines() if x.strip()]


def main():
    print("WB2.12-c  Trajectories and the cost of a loop")
    tasks = {t["id"]: t for t in a.TASKS}
    for tid in ("K20", "K17"):
        r = next(x for x in rows(1) if x["task"] == tid and x["attempt"] == 1)
        run = a.run_loop(tasks[tid], a.replay_model(r["calls"]), harness=1)
        print(f"trajectory {tid} (harness 1, attempt 1): {tasks[tid]['request']}")
        for i, (s, c) in enumerate(zip(run["steps"], r["calls"]), 1):
            args = ", ".join(f"{k}={s['args'][k]}" for k in sorted(s["args"])) if isinstance(s["args"], dict) else ""
            print(f"   step {i}: {s['tool']}({args}) -> {s['kind']}: {s['result'][:70]} [{c['prompt_tokens']} prompt tokens]")
        print(f"   stop: {run['stop']}; checker: {'accepted' if run['verified'] else 'rejected'}")
    for h in (1, 2):
        pos = {}
        for r in rows(h):
            if r["attempt"] == 1:
                for i, c in enumerate(r["calls"]):
                    pos.setdefault(i + 1, []).append(c["prompt_tokens"])
        full = max(len(v) for v in pos.values())
        xs = [i for i in sorted(pos) if len(pos[i]) == full]     # only steps every attempt reached: no survivor bias
        ys = [sum(pos[i]) / len(pos[i]) for i in xs]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        icpt = my - slope * mx
        print(f"harness {h}: mean prompt tokens by step " + ", ".join(f"{i}: {sum(pos[i]) / len(pos[i]):.0f} (n={len(pos[i])})" for i in sorted(pos))
              + f"; line through steps {xs[0]} to {xs[-1]} (reached by all {full}): {icpt:.0f} + {slope:.1f} x step")


if __name__ == "__main__":
    main()

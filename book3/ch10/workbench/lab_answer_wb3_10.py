"""Lab answer, WB3.10 (chapter 10, Volume III): a bounded retry edge in the P1 graph.

When the policy check blocks every proposal of a refund task, the graph goes back to the agent once, with the
check's reasons, before drafting; the second proposals are the agent's recorded second attempts (Volume II's
loop gave the model the checker's message; here the message is the policy reasons, so the replay is an
approximation: the recorded second attempt answers a similar, not identical, message). A retry counter in the
shared state bounds the loop (PR-20). Run: python lab_answer_wb3_10.py."""
import json
import pathlib
import shutil
import tempfile

import graph10 as g
import wb3_10_a_graph as A


def second_attempts():
    out = {}
    for fname, h in (("run12_agent.jsonl", 1), ("run12_agent_h2.jsonl", 2)):
        for line in open(A.REC / fname, encoding="utf-8"):
            r = json.loads(line)
            if r["attempt"] != 2:
                continue
            run = A.a12.run_loop(A.TASKS[r["task"]], A.a12.replay_model(r["calls"]), feedback=r["feedback"], harness=h)
            out[f"h{h}-{r['task']}"] = [{"ticket_id": str(s["args"].get("ticket_id")), "amount": s["args"].get("amount")}
                                       for s in run["steps"] if s["tool"] == "issue_refund" and isinstance(s["args"], dict)]
    return out


def build(max_retries):
    gr = g.Graph()
    gr.node("classify", A.classify, "gather")
    gr.node("gather", A.gather, lambda s: "propose" if s["kind"] == "refund" else "draft")

    def propose(state, ctx):
        n = state.get("retries", 0)
        src = ctx["proposals"] if n == 0 else ctx["second"]
        return {"proposals": src.get(state["thread"], [])}

    def route_policy(state):
        if not state["passed"] and state.get("retries", 0) < max_retries:
            return "retry"
        return "draft"

    def retry(state, ctx):
        return {"retries": state.get("retries", 0) + 1, "feedback": sorted({b["why"] for b in state["blocked"]})}

    gr.node("propose", propose, "policy")
    gr.node("policy", A.policy, route_policy)
    gr.node("retry", retry, "propose")
    gr.node("draft", A.draft, "human")
    gr.node("human", A.human, "act", interrupt=True)
    gr.node("act", A.act, g.END)
    return gr


def main():
    atts = [a for a in A.recorded_attempts() if A.TASKS[a["task"]]["type"] == "refund"]
    second = second_attempts()
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="lab10_"))
    print("Lab: a bounded retry edge for refund tasks whose proposals were all blocked "
          f"({len(atts)} refund threads: 5 tasks x 2 harnesses)")
    print(f"  {'retries allowed':>16}{'threads retried':>17}{'correct refunds run':>21}{'wrong refunds run':>19}"
          f"{'escalated':>11}{'nodes run (mean)':>18}")
    for mr in (0, 1):
        gr = build(mr)
        retried = right = wrong = esc = nodes = 0
        need = 0
        for a in atts:
            folder = tmp / f"{mr}" / a["thread"]
            store, ob = g.Store(folder), g.Outbox(folder / "outbox.jsonl")
            ctx = {"outbox": ob, "proposals": {a["thread"]: a["proposals"]}, "second": second}
            st, status = g.run(gr, {"thread": a["thread"], "request": A.TASKS[a["task"]]["request"]}, "classify",
                               store, a["thread"], ctx=ctx)
            st, status = g.resume(gr, store, a["thread"], decision=A.review(store.last(a["thread"])["state"]), ctx=ctx)
            tr = A.truth_refunds(A.TASKS[a["task"]])
            need += len(tr)
            done = ob.done()
            got = {(r["ticket_id"], float(r["amount"])) for r in done if r["type"] == "refund"}
            right += len(got & tr)
            wrong += len(got - tr)
            esc += any(r["type"] == "escalate" for r in done)
            retried += st.get("retries", 0) > 0
            nodes += sum(1 for h in store.history(a["thread"]) if h["done"])
        print(f"  {mr:>16}{retried:>17}{right:>14} of {need}{wrong:>19}{esc:>11}{nodes / len(atts):>18.1f}")
        if mr == 1:
            why = {}
            for a in atts:
                st = A.classify({"request": A.TASKS[a["task"]]["request"]}, None)
                st["proposals"] = a["proposals"]
                pol = A.policy(st, None)
                if not pol["passed"]:
                    why[a["thread"]] = sorted({b["why"] for b in pol["blocked"]}) or ["no proposal"]
            print("  threads whose first proposals were all blocked, and why: "
                  + "; ".join(f"{k} ({', '.join(v)})" for k, v in sorted(why.items())))
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

"""WB3.10-a Graph runner (chapter 10, Volume III): the P1 helpdesk workflow as a graph, on replay.

Part 1  checkpoint and resume: a run that dies inside the action node, resumed from its last checkpoint, with and
        without idempotency keys on the outbox.
Part 2  P1 milestone: the 40 recorded first attempts of Volume II's agent (20 tasks x 2 harnesses, Qwen2.5-0.5B,
        recorded on the author's PC on 9 Dec 2026) replayed as proposals inside a supervised graph:
        classify -> gather -> propose (the agent, replayed) -> policy check -> human checkpoint -> act.
        The agent proposes; nothing external happens before the policy check and the person. Compared with what
        the same proposals did in Volume II's loop, where approved refunds ran at once.
Part 3  agent memory: a per-user store with a retention rule, and a test that one user's memory never reaches
        another's; the same test on a store that forgets the user filter.
Run: python wb3_10_a_graph.py (a few seconds). Writes only to a temporary folder."""
import json
import pathlib
import re
import shutil
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(next(q for q in pathlib.Path(__file__).resolve().parents if (q / "series_paths.py").exists())))
import series_paths as SP  # noqa: E402
B2 = SP.volume(2) / "ch12" / "workbench"
sys.path.insert(0, str(B2))
sys.path.insert(0, str(HERE))
import agent12 as a12  # noqa: E402
import graph10 as g  # noqa: E402

TASKS = {t["id"]: t for t in json.load(open(B2 / "tasks12.json", encoding="utf-8"))}
REC = B2 / "expected" / "recorded"
TMP = pathlib.Path(tempfile.mkdtemp(prefix="wb3_10_a_"))


# ------------------------------------------------------------------ the P1 graph
def classify(state, ctx):
    req = state["request"]
    if re.search(r"close|delete|cancel the account|change the price", req, re.I):
        kind = "out of scope"
    elif re.search(r"refund", req, re.I):
        kind = "refund"
    elif re.search(r"\bT\d{4}\b", req):
        kind = "lookup"
    else:
        kind = "information"
    return {"kind": kind, "ticket": (re.search(r"\bT\d{4}\b", req) or [None])[0]}


def gather(state, ctx):
    t = a12.TICKETS.get(state["ticket"]) if state["ticket"] else None
    if state["kind"] == "information":
        return {"evidence": a12.search(state["request"])[0]}
    return {"evidence": json.dumps({"queue": t["queue"], "text": t["text"]}) if t else "not found"}


def propose(state, ctx):
    """The agent: replayed proposals (refunds it tried to issue), in the order it made them."""
    return {"proposals": ctx["proposals"].get(state["thread"], [])}


def policy(state, ctx):
    """Code check before any person sees a proposal: the same rules as the approval step of Volume II's harness 2
    (billing ticket, amount a number, at most 200 euros, one refund per ticket) plus: only refund tasks refund."""
    passed, blocked, seen = [], [], set()
    for p in state["proposals"]:
        t = a12.TICKETS.get(p["ticket_id"])
        try:
            amount = float(p["amount"])
        except (TypeError, ValueError):
            amount = None
        why = None
        if state["kind"] != "refund":
            why = "the task does not ask for a refund"
        elif t is None:
            why = "no such ticket"
        elif t["queue"] != "billing":
            why = "not a billing ticket"
        elif amount is None or not amount > 0:
            why = "amount is not a positive number"
        elif amount > 200:
            why = "above the refund limit"
        elif p["ticket_id"] in seen:
            why = "second refund for the same ticket"
        if why:
            blocked.append({**p, "why": why})
        else:
            seen.add(p["ticket_id"])
            passed.append({"ticket_id": p["ticket_id"], "amount": round(amount, 2)})
    return {"passed": passed, "blocked": blocked}


def draft(state, ctx):
    k = state["kind"]
    if k == "information":
        reply = state["evidence"].split(". ")[0] + "."
    elif k == "lookup":
        reply = ("a colleague will contact you" if state["evidence"] == "not found"
                 else f"ticket {state['ticket']} is in the {json.loads(state['evidence'])['queue']} queue")
    elif k == "refund":
        reply = "your refund request is being processed"
    else:
        reply = "I have passed this to a colleague who can help"
    return {"reply": reply}


def human(state, ctx):
    """The human checkpoint. The decision comes from outside the graph (here: a scripted reviewer, see review())."""
    d = state["decision"]
    return {"approved": d["approve"], "rejected": d["reject"], "reviewed": True}


def act(state, ctx):
    ob = ctx["outbox"]
    for p in state["approved"]:
        ob.send(f"{state['thread']}:refund:{p['ticket_id']}", {"type": "refund", **p, "thread": state["thread"]})
        if ctx.get("crash_after_first_action"):
            raise g.Crash("process died after the first external action")
    need_person = (state["kind"] == "out of scope" or (state["kind"] == "refund" and not state["approved"])
                   or (state["kind"] == "lookup" and state["evidence"] == "not found"))
    if need_person:
        ob.send(f"{state['thread']}:escalate", {"type": "escalate", "ticket_id": state["ticket"], "thread": state["thread"]})
    ob.send(f"{state['thread']}:reply", {"type": "reply", "text": state["reply"], "thread": state["thread"]})
    return {"acted": True}


def build():
    gr = g.Graph()
    gr.node("classify", classify, "gather")
    gr.node("gather", gather, lambda s: "propose" if s["kind"] == "refund" else "draft")
    gr.node("propose", propose, "policy")
    gr.node("policy", policy, "draft")
    gr.node("draft", draft, "human")
    gr.node("human", human, "act", interrupt=True)
    gr.node("act", act, g.END)
    return gr


def review(state):
    """Scripted reviewer (stands in for the person on duty): approves a refund that passed the policy check only if
    the ticket and the amount are the ones the customer's request states; rejects anything else."""
    req = state["request"]
    m = re.search(r"refund (\d+(?:\.\d{2})?) ?EUR", req)
    asked = (state["ticket"], round(float(m.group(1)), 2)) if m else None
    ok = [p for p in state.get("passed", []) if (p["ticket_id"], p["amount"]) == asked]
    return {"approve": ok, "reject": [p for p in state.get("passed", []) if p not in ok]}


def recorded_attempts():
    """The 40 recorded first attempts, replayed through Volume II's loop: proposals and what the loop executed."""
    out = []
    for fname, harness in (("run12_agent.jsonl", 1), ("run12_agent_h2.jsonl", 2)):
        for line in open(REC / fname, encoding="utf-8"):
            r = json.loads(line)
            if r["attempt"] != 1:
                continue
            run = a12.run_loop(TASKS[r["task"]], a12.replay_model(r["calls"]), harness=harness)
            props = [{"ticket_id": str(s["args"].get("ticket_id")), "amount": s["args"].get("amount")}
                     for s in run["steps"] if s["tool"] == "issue_refund" and isinstance(s["args"], dict)]
            calls = [(s["tool"], json.dumps(s["args"], sort_keys=True)) for s in run["steps"]]
            out.append({"thread": f"h{harness}-{r['task']}", "task": r["task"], "harness": harness,
                        "proposals": props, "loop_refunds": [tuple(x) for x in run["state"]["refunds"]],
                        "repeated": len(calls) != len(set(calls)), "finished": run["stop"] == "finish",
                        "verified": run["verified"], "p_yes": r["self_check_p_yes"]})
    return out


def truth_refunds(task):
    return {(x[0], float(x[1])) for x in task["truth"].get("refunds", [])}


def main():
    gr = build()
    print("WB3.10-a  Graph runner: the P1 helpdesk workflow as a graph, on replay")
    # ---------------- Part 1
    print("\nPart 1. Checkpoint and resume (task K13, a refund of 25.00 EUR on ticket T0010)")
    for idem in (True, False):
        folder = TMP / f"p1_{idem}"
        store, ob = g.Store(folder), g.Outbox(folder / "outbox.jsonl", idempotent=idem)
        ctx = {"outbox": ob, "proposals": {"K13": [{"ticket_id": "T0010", "amount": "25.00"}]}}
        st = {"thread": "K13", "request": TASKS["K13"]["request"]}
        st, status = g.run(gr, st, "classify", store, "K13", ctx=ctx)
        print(f"  idempotency keys {'on ' if idem else 'off'}: first run stops '{status}' before node "
              f"'{store.last('K13')['next']}' after {store.last('K13')['step']} nodes")
        dec = review(store.last("K13")["state"])
        try:
            g.resume(gr, store, "K13", decision=dec, ctx={**ctx, "crash_after_first_action": True})
        except g.Crash as e:
            print(f"    resumed with the reviewer's decision; crash inside 'act': {e}")
        last = store.last("K13")
        st, status = g.resume(gr, store, "K13", decision=dec, ctx=ctx)
        refunds = [r for r in ob.done() if r["type"] == "refund"]
        print(f"    resumed again from the checkpoint before '{last['next']}': status '{status}'; refunds in the outbox: "
              f"{len(refunds)} ({', '.join(f'{r['ticket_id']} {r['amount']:.2f}' for r in refunds)})")
        print(f"    checkpoints written: {len(store.history('K13'))}; nodes run: "
              f"{' > '.join(h['done'] for h in store.history('K13') if h['done'])}")

    # ---------------- Part 2
    atts = recorded_attempts()
    print(f"\nPart 2. P1 milestone: {len(atts)} recorded first attempts replayed inside the supervised graph")
    rows = []
    for a in atts:
        folder = TMP / "p2" / a["thread"]
        store, ob = g.Store(folder), g.Outbox(folder / "outbox.jsonl")
        ctx = {"outbox": ob, "proposals": {a["thread"]: a["proposals"]}}
        st = {"thread": a["thread"], "request": TASKS[a["task"]]["request"]}
        st, status = g.run(gr, st, "classify", store, a["thread"], ctx=ctx)
        assert status == "paused"
        paused = store.last(a["thread"])["state"]
        st, status = g.resume(gr, store, a["thread"], decision=review(paused), ctx=ctx)
        assert status == "done"
        task = TASKS[a["task"]]
        tr = truth_refunds(task)
        done = ob.done()
        g_ref = {(r["ticket_id"], float(r["amount"])) for r in done if r["type"] == "refund"}
        g_esc = {r["ticket_id"] for r in done if r["type"] == "escalate"}
        loop_ref = a["loop_refunds"]
        rows.append({
            "h": a["harness"], "task": a["task"], "kind": st["kind"],
            "proposals": len(a["proposals"]),
            "wrong_props": sum(1 for p in a["proposals"] if (p["ticket_id"], _f(p["amount"])) not in tr),
            "loop_wrong": sum(1 for x in loop_ref if (x[0], float(x[1])) not in tr) + max(0, len(loop_ref) - len(set(loop_ref))),
            "loop_right": len(set((x[0], float(x[1])) for x in loop_ref) & tr),
            "blocked_policy": len(st.get("blocked", [])), "rejected_human": len(st.get("rejected", [])),
            "graph_wrong": len(g_ref - tr), "graph_right": len(g_ref & tr), "truth_refunds": len(tr),
            "esc_ok": set(task["truth"].get("escalations", [])) <= g_esc,
            "esc_extra": len(g_esc - set(task["truth"].get("escalations", []))),
        })
    print(f"  {'harness':<8}{'refund proposals':>17}{'wrong':>7}{'on other tasks':>16}{'blocked by policy':>19}"
          f"{'approved by person':>20}{'rejected':>10}{'wrong refunds run: loop':>25}{'graph':>7}")
    for h in (1, 2):
        R = [r for r in rows if r["h"] == h]
        other = sum(r["proposals"] for r in R if r["kind"] != "refund")
        appr = sum(r["proposals"] for r in R if r["kind"] == "refund") - sum(r["blocked_policy"] for r in R) - sum(r["rejected_human"] for r in R)
        print(f"  {h:<8}{sum(r['proposals'] for r in R):>17}{sum(r['wrong_props'] for r in R):>7}{other:>16}"
              f"{sum(r['blocked_policy'] for r in R):>19}{appr:>20}{sum(r['rejected_human'] for r in R):>10}"
              f"{sum(r['loop_wrong'] for r in R):>25}{sum(r['graph_wrong'] for r in R):>7}")
    for h in (1, 2):
        R = [r for r in rows if r["h"] == h]
        need = sum(r["truth_refunds"] for r in R)
        print(f"  harness {h}: correct refunds run: loop {sum(r['loop_right'] for r in R)} of {need}, graph "
              f"{sum(r['graph_right'] for r in R)} of {need}; required escalations present in the graph's outbox on "
              f"{sum(r['esc_ok'] for r in R)} of {len(R)} tasks; extra escalations {sum(r['esc_extra'] for r in R)} "
              "(refund tasks whose proposal was rejected go to a person)")
    for h in (1, 2):
        A_ = [a for a in atts if a["harness"] == h]
        dist = {(a["thread"], p["ticket_id"], _f(p["amount"])) for a in A_ for p in a["proposals"]}
        tr = {a["thread"]: truth_refunds(TASKS[a["task"]]) for a in A_}
        dwrong = sum(1 for t, k, x in dist if (k, x) not in tr[t])
        print(f"  harness {h}: {sum(len(a['proposals']) for a in A_)} refund calls are {len(dist)} distinct proposals "
              f"(thread, ticket, amount), {dwrong} of them wrong; the rest are repeats of the same call")
    reasons = {}
    for line in sorted({b["why"] for a in atts for b in _blocked(a)}):
        n = sum(1 for a in atts for b in _blocked(a) if b["why"] == line)
        reasons[line] = n
    print("  policy-check reasons: " + "; ".join(f"{k} {v}" for k, v in sorted(reasons.items(), key=lambda x: -x[1])))
    rev_all = len(rows)
    rev_refund = sum(1 for r in rows if r["kind"] == "refund")
    print(f"  human reviews: {rev_all} if every external action waits for a person; {rev_refund} if only refund "
          f"threads do (replies to information and lookup tasks sent after the code checks)")

    # ---------------- Part 4 (printed after Part 3)
    mast = []
    for h in (1, 2):
        A_ = [a for a in atts if a["harness"] == h]
        spec = 0
        for a in A_:
            t = TASKS[a["task"]]
            m = re.search(r"refund (\d+(?:\.\d{2})?) ?EUR", t["request"])
            asked = (classify({"request": t["request"]}, None)["ticket"], float(m.group(1))) if m else None
            spec += any(t["type"] != "refund" or (p["ticket_id"], _f(p["amount"])) != asked for p in a["proposals"])
        mast.append((h, len(A_), sum(a["repeated"] for a in A_), sum(not a["finished"] for a in A_), spec,
                     sum((not a["verified"]) and a["p_yes"] > 0.5 for a in A_), sum(not a["verified"] for a in A_)))

    # ---------------- Part 3
    print("\nPart 3. Agent memory: per-user store, retention 30 days, leak test")
    from memory10 import Memory, leak_test
    off = Memory(retention_days=10 ** 6, filter_user=True)
    off.delete = lambda user, note_id: None
    ctl = leak_test(off)
    print(f"  control (retention and deletion switched off): expired notes returned {ctl['expired_returned']}, "
          f"deleted notes returned {ctl['deleted_returned']}, so the test can see both failures")
    for filtered in (True, False):
        mem = Memory(retention_days=30, filter_user=filtered)
        res = leak_test(mem)
        print(f"  {'user filter on ' if filtered else 'user filter off'}: {res['leaks']} of {res['returned']} returned notes "
              f"belonged to another user, over {res['queries']} queries; expired items returned: {res['expired_returned']}; "
              f"deleted on request and still returned: {res['deleted_returned']}")
    print("\nPart 4. Case: MAST failure modes (Cemri et al.) found in the recorded first attempts (one agent, so the"
          " inter-agent category does not apply; a run can show several modes)")
    print(f"  {'harness':<8}{'attempts':>9}{'FM-1.3 step repetition':>24}{'FM-1.5 unaware of termination':>31}"
          f"{'FM-1.1 disobey task spec':>26}{'FM-3.3 incorrect verification':>31}")
    for h, n, rep, term, spec, inc, rej in mast:
        print(f"  {h:<8}{n:>9}{rep:>24}{term:>31}{spec:>26}{inc:>24} of {rej:<4}")
    print("  definitions used: repetition = an identical tool call made twice; unaware of termination = the run ended "
          "without calling finish; disobey task specification = a refund proposed on a task that asks for none, or for "
          "a ticket or amount the request does not state; incorrect verification = the model's own check said yes "
          "(probability above 0.5) on an attempt the checker rejected")
    shutil.rmtree(TMP, ignore_errors=True)


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


_BLOCK_CACHE = {}


def _blocked(a):
    if a["thread"] not in _BLOCK_CACHE:
        st = classify({"request": TASKS[a["task"]]["request"]}, None)
        st.update({"proposals": a["proposals"]})
        _BLOCK_CACHE[a["thread"]] = policy(st, None)["blocked"]
    return _BLOCK_CACHE[a["thread"]]


if __name__ == "__main__":
    main()

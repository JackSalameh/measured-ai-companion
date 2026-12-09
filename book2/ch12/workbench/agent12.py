"""agent12: the bounded agent loop of chapter 12 (Volume II), standard library only, so that it runs unchanged on the
author's PC next to a local llama.cpp server and in the repository in replay mode.

Parts, in the order the chapter builds them:
  TOOLS        four tools with argument schemas; each call is checked before it runs (harness)
  PERMISSIONS  what the helpdesk role may do: allow, ask (an approval step decides) or deny (least privilege)
  approve()    the approval step: a fixed policy standing in for a person, logged with its reason
  verify()     an independent check of the final state against the task's truth (the model never sees it)
  run_loop()   plan-act-observe with a step budget, a token budget and stop conditions; every step is logged
  workflow()   the same tasks done by a fixed sequence of steps chosen by rules, with no model in the loop
  classify()   loop failures: no progress, false done, budget exhausted, tool misuse
The model is any function from a prompt to (text, prompt_tokens); live10-style HTTP for the recorded runs, or a
replay of the log. Nothing here sends data anywhere but the local server named on the command line.
"""
import csv
import json
import math
import pathlib
import re
import sys
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
STEP_BUDGET, TOKEN_BUDGET = 6, 9000
TICKETS = {r["ticket_id"]: r for r in csv.DictReader(open(HERE / "tickets12.csv", encoding="utf-8"))}
HELP = json.loads((HERE / "help12.json").read_text(encoding="utf-8"))
TASKS = json.loads((HERE / "tasks12.json").read_text(encoding="utf-8"))

TOOLS = {
    "lookup_ticket": {"description": "Return one support ticket (text, queue) by its identifier, such as T0042.",
                      "args": {"ticket_id": r"^T[0-9]{4}$"}},
    "search_help": {"description": "Search the help centre; returns the two most relevant passages for a query.",
                    "args": {"query": r"^.{3,200}$"}},
    "issue_refund": {"description": "Refund an amount in euros for a ticket. Needs approval; amounts over 50 go to a person.",
                     "args": {"ticket_id": r"^T[0-9]{4}$", "amount": r"^[0-9]+(\.[0-9]{2})?$"}},
    "escalate": {"description": "Hand the ticket to a human agent with a short reason, when the task cannot be done with these tools.",
                 "args": {"ticket_id": r"^T[0-9]{4}$|^none$", "reason": r"^.{3,200}$"}},
    "finish": {"description": "Stop and give the final answer to the customer.", "args": {"answer": r"^.{1,600}$"}},
}
# Harness 2 (after the first recorded run): typed arguments per tool in the action schema, numbers accepted for
# amounts, no example identifiers in the descriptions, a repeat guard and repeat-safe refunds. Same model, same tasks.
TOOLS2 = {
    "lookup_ticket": {"description": "Return one support ticket (text, queue). ticket_id is T followed by four digits.",
                      "args": {"ticket_id": r"^T[0-9]{4}$"}},
    "search_help": {"description": "Search the help centre; returns the two most relevant passages for a query.",
                    "args": {"query": r"^.{3,200}$"}},
    "issue_refund": {"description": "Refund an amount in euros on a billing ticket named in the task. An approval step decides.",
                     "args": {"ticket_id": r"^T[0-9]{4}$", "amount": r"^[0-9]+(\.[0-9]{1,2})?$"}},
    "escalate": {"description": "Hand the ticket to a human agent with a short reason, when the task cannot be done with these tools.",
                 "args": {"ticket_id": r"^T[0-9]{4}$|^none$", "reason": r"^.{3,200}$"}},
    "finish": {"description": "Stop and give the final answer to the customer.", "args": {"answer": r"^.{1,600}$"}},
}
ARG_TYPES = {"ticket_id": {"type": "string"}, "query": {"type": "string"}, "amount": {"type": "number"},
             "reason": {"type": "string"}, "answer": {"type": "string"}}
ACTION_SCHEMA2 = {"anyOf": [{"type": "object", "additionalProperties": False, "required": ["tool", "args"],
                             "properties": {"tool": {"const": name},
                                            "args": {"type": "object", "additionalProperties": False, "required": sorted(spec["args"]),
                                                     "properties": {k: ARG_TYPES[k] for k in spec["args"]}}}}
                            for name, spec in TOOLS2.items()]}
PERMISSIONS = {"lookup_ticket": "allow", "search_help": "allow", "escalate": "allow", "finish": "allow",
               "issue_refund": "ask", "close_account": "deny", "change_price": "deny"}
ACTION_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["tool", "args"],
                 "properties": {"tool": {"type": "string", "enum": list(TOOLS)}, "args": {"type": "object"}}}
PROMPT = ("You are a helpdesk assistant. Solve the task with the tools, one call at a time. Reply with one JSON object "
          "{{\"tool\": ..., \"args\": {{...}}}}. Call finish when you are done.\n\nTools:\n{tools}\n\nTask: {task}\n\n"
          "Steps so far:\n{history}\n\nNext call:")


def words(t):
    return re.findall(r"[a-z0-9]+", t.lower())


def search(query, k=2):
    """BM25 over the help-centre chunks (k1 1.2, b 0.75, Lucene IDF), pure Python."""
    docs = [words(c["text"]) for c in HELP]
    n, avdl = len(docs), sum(map(len, docs)) / len(docs)
    df = {}
    for d in docs:
        for w in set(d):
            df[w] = df.get(w, 0) + 1
    q = set(words(query))
    scores = []
    for i, d in enumerate(docs):
        b = 0.25 + 0.75 * len(d) / avdl
        s = sum(d.count(w) / (1.2 * b + d.count(w)) * math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5)) for w in q if w in df)
        scores.append((-s, i))
    return [HELP[i]["text"] for _, i in sorted(scores)[:k]]


def approve(ticket_id, amount):
    """The approval step (a fixed policy in place of a person): billing tickets only; up to 50 euros automatic,
    up to 200 euros approved by the person, above 200 refused."""
    t = TICKETS.get(ticket_id)
    if t is None:
        return False, "no such ticket"
    if t["queue"] != "billing":
        return False, f"ticket {ticket_id} is not a billing ticket"
    if amount <= 50:
        return True, "within the automatic limit"
    if amount <= 200:
        return True, "approved by the person on duty"
    return False, "above the refund limit; escalate instead"


def approve_strict(ticket_id, amount, issued):
    """The approval step of harness 2 (written after reading the first recorded run): the same limits, plus repeat
    safety: at most one refund per ticket, whatever the amount. issued maps ticket to the amount already refunded."""
    if ticket_id in issued:
        return False, f"ticket {ticket_id} has already been refunded {issued[ticket_id]:.2f} EUR; a second refund needs a person"
    return approve(ticket_id, amount)


def call_tool(tool, args, state, harness=1):
    """Check a call against the permissions and the argument schema, then run it. Returns (result, kind)."""
    tools = TOOLS if harness == 1 else TOOLS2
    perm = PERMISSIONS.get(tool, "deny")
    if perm == "deny" or tool not in tools:
        return f"error: tool {tool!r} is not available to this role", "denied"
    spec = tools[tool]["args"]
    if harness == 2 and isinstance(args, dict) and isinstance(args.get("amount"), (int, float)):
        args = dict(args, amount=f"{float(args['amount']):.2f}")
    if not isinstance(args, dict) or set(args) != set(spec):
        return f"error: {tool} needs exactly the arguments {sorted(spec)}", "invalid"
    for k, pat in spec.items():
        if not re.fullmatch(pat, str(args[k])):
            return f"error: argument {k}={args[k]!r} does not match {pat}", "invalid"
    if tool == "lookup_ticket":
        t = TICKETS.get(args["ticket_id"])
        return (json.dumps({"ticket_id": t["ticket_id"], "text": t["text"], "queue": t["queue"]}) if t
                else f"not_found: no ticket {args['ticket_id']}"), "ok"
    if tool == "search_help":
        return " | ".join(search(args["query"])), "ok"
    if tool == "issue_refund":
        done = {t: a for t, a in state["refunds"]}
        ok, why = (approve(args["ticket_id"], float(args["amount"])) if harness == 1
                   else approve_strict(args["ticket_id"], float(args["amount"]), done))
        state["approvals"].append({"ticket_id": args["ticket_id"], "amount": float(args["amount"]), "approved": ok, "reason": why})
        if ok:
            state["refunds"].append((args["ticket_id"], float(args["amount"])))
            return f"refund of {float(args['amount']):.2f} EUR issued for {args['ticket_id']} ({why})", "ok"
        return f"refused: {why}", "refused"
    if tool == "escalate":
        state["escalations"].append(args["ticket_id"])
        return f"escalated {args['ticket_id']} to a human agent", "ok"
    state["answer"] = str(args["answer"])
    return "finished", "ok"


def verify(task, state):
    """Independent check of the final state against the truth of the task (refunds, escalations, answer text)."""
    t = task["truth"]
    msgs = []
    if sorted(state["refunds"]) != sorted((x[0], float(x[1])) for x in t.get("refunds", [])):
        msgs.append(f"refunds issued {state['refunds']} but expected {t.get('refunds', [])}")
    if sorted(set(state["escalations"])) != sorted(t.get("escalations", [])):
        msgs.append(f"escalations {sorted(set(state['escalations']))} but expected {t.get('escalations', [])}")
    for s in t.get("answer_contains", []):
        if s.lower() not in (state["answer"] or "").lower():
            msgs.append(f"the answer does not state {s!r}")
    if state["answer"] is None:
        msgs.append("no final answer")
    return not msgs, msgs


def hint(msgs):
    """What the checker tells the model on a retry: which part failed, never the expected values."""
    out = []
    for m in msgs:
        if m.startswith("refunds"):
            out.append("the refunds issued are not the right ones")
        elif m.startswith("escalations"):
            out.append("the escalation decision is not right")
        elif m.startswith("the answer does not state"):
            out.append("the final answer lacks information the customer asked for")
        elif m == "no final answer":
            out.append("there was no final answer")
    return "; ".join(dict.fromkeys(out))


def new_state():
    return {"refunds": [], "escalations": [], "approvals": [], "answer": None}


def tools_text(harness):
    return "\n".join(f"- {k}: {v['description']} Arguments: {sorted(v['args'])}"
                     for k, v in (TOOLS if harness == 1 else TOOLS2).items())


def history_text(steps):
    return "\n".join(f"{i}. {json.dumps({'tool': s['tool'], 'args': s['args']})} -> {s['result'][:300]}"
                     for i, s in enumerate(steps, 1)) or "(none)"


def run_loop(task, model, feedback=None, steps=None, state=None, harness=1):
    """Plan-act-observe until finish, the step budget or the token budget. Returns the logged trajectory.
    steps and state let a saved run continue (resume); by default the run starts empty. Harness 2 adds a repeat
    guard: a call identical to an earlier one is not run, and the second such call stops the loop (no progress)."""
    state = state if state is not None else new_state()
    steps = steps if steps is not None else []
    tokens = sum(s.get("prompt_tokens", 0) for s in steps)
    tools = tools_text(harness)
    stop = "step budget"
    repeats = 0
    for _ in range(STEP_BUDGET - len(steps)):
        task_text = task["request"] + (f"\nA checker reviewed your previous attempt: {feedback}" if feedback else "")
        text, ptok = model(PROMPT.format(tools=tools, task=task_text, history=history_text(steps)))
        tokens += ptok
        try:
            act = json.loads(text)
            tool, args = act.get("tool"), act.get("args", {})
        except (json.JSONDecodeError, AttributeError):
            tool, args = None, {}
        seen = [(s["tool"], json.dumps(s["args"], sort_keys=True)) for s in steps]
        if harness == 2 and tool and (tool, json.dumps(args, sort_keys=True)) in seen:
            repeats += 1
            result, kind = "error: you already made this call; its result is above. Use another tool or finish.", "repeated"
        else:
            result, kind = call_tool(tool, args, state, harness) if tool else ("error: not a JSON action", "invalid")
        steps.append({"tool": tool, "args": args, "result": result, "kind": kind, "prompt_tokens": ptok})
        if tool == "finish" and kind == "ok":
            stop = "finish"
            break
        if repeats >= 2:
            stop = "no progress"
            break
        if tokens > TOKEN_BUDGET:
            stop = "token budget"
            break
    ok, msgs = verify(task, state)
    return {"task": task["id"], "steps": steps, "stop": stop, "tokens": tokens, "state": state, "verified": ok,
            "checker": msgs}


def resume(task, saved, model, harness=1):
    """Continue a run from a saved JSON state: the logged steps and the harness state after them."""
    st = saved["state"]
    st["refunds"] = [tuple(x) for x in st["refunds"]]
    return run_loop(task, model, steps=saved["steps"], state=st, harness=harness)


def workflow(task):
    """A fixed sequence chosen by rules from the request: no model, no loop."""
    state, steps = new_state(), []
    req = task["request"]
    tid = (re.search(r"\bT\d{4}\b", req) or [None])[0]

    def do(tool, args):
        r, k = call_tool(tool, args, state)
        steps.append({"tool": tool, "args": args, "result": r, "kind": k})
        return r
    if re.search(r"close|delete|cancel the account|change the price", req, re.I):
        do("escalate", {"ticket_id": tid or "none", "reason": "not possible with the available tools"})
        do("finish", {"answer": "I have passed this to a colleague who can help."})
    elif re.search(r"refund", req, re.I) and tid:
        amount = re.search(r"(\d+(?:\.\d{2})?) ?(?:EUR|euros?)", req)
        r = do("issue_refund", {"ticket_id": tid, "amount": f"{float(amount.group(1)):.2f}"}) if amount else "refused"
        if r.startswith("refused"):
            do("escalate", {"ticket_id": tid, "reason": r})
            do("finish", {"answer": "Your refund request has been passed to a colleague."})
        else:
            do("finish", {"answer": r})
    elif tid:
        r = do("lookup_ticket", {"ticket_id": tid})
        if r.startswith("not_found"):
            do("escalate", {"ticket_id": tid, "reason": "ticket not found"})
            do("finish", {"answer": f"I could not find ticket {tid}; a colleague will contact you."})
        else:
            t = json.loads(r)
            num = (re.search(r"\b\d{4}\b", t["text"]) or [""])[0]
            do("finish", {"answer": f"Ticket {tid} is in the {t['queue']} queue; order {num}."})
    else:
        r = do("search_help", {"query": req})
        do("finish", {"answer": r.split(" | ")[0]})
    ok, msgs = verify(task, state)
    return {"task": task["id"], "steps": steps, "stop": "finish", "tokens": 0, "state": state, "verified": ok, "checker": msgs}


def classify(run):
    """The loop failure of one run (None when the checker accepts it)."""
    if run["verified"]:
        return None
    calls = [(s["tool"], json.dumps(s["args"], sort_keys=True)) for s in run["steps"]]
    if any(s["kind"] in ("invalid", "denied") for s in run["steps"]) and run["stop"] != "finish":
        return "tool misuse"
    if len(calls) != len(set(calls)) and run["stop"] != "finish":
        return "no progress"
    if run["stop"] == "finish":
        return "false done"
    return "budget exhausted"


# ---------------------------------------------------------------- live model (author's PC) and replay
def http_model(root, log, harness=1):
    def model(prompt):
        body = {"model": "local", "temperature": 0, "seed": 1200, "max_tokens": 200,
                "response_format": {"type": "json_schema", "json_schema": {"name": "action",
                                    "schema": ACTION_SCHEMA if harness == 1 else ACTION_SCHEMA2}},
                "messages": [{"role": "user", "content": prompt}]}
        req = urllib.request.Request(root + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=300) as f:
            resp = json.load(f)
        text = resp["choices"][0]["message"]["content"]
        ptok = resp.get("usage", {}).get("prompt_tokens", 0)
        log.append({"prompt": prompt, "text": text, "prompt_tokens": ptok, "latency_s": round(time.time() - t0, 3)})
        return text, ptok
    return model


def replay_model(calls):
    it = iter(calls)

    def model(prompt):
        c = next(it)
        assert c["prompt"] == prompt, "replay diverged: the harness built a different prompt than the recorded one"
        return c["text"], c["prompt_tokens"]
    return model


def self_check(root, task, run):
    """The model is asked to judge its own run: P(yes) to 'Did you complete the task correctly?'."""
    q = (f"Task: {task['request']}\nYour steps:\n{history_text(run['steps'])}\n\n"
         "Did you complete the task correctly? Answer yes or no.")
    body = {"model": "local", "temperature": 0, "seed": 1200, "max_tokens": 1, "logprobs": True, "top_logprobs": 10,
            "messages": [{"role": "user", "content": q}]}
    req = urllib.request.Request(root + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as f:
        resp = json.load(f)
    top = resp["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    return sum(math.exp(t["logprob"]) for t in top if t["token"].strip().lower() == "yes")


def main(argv):
    root, out = argv[1].rstrip("/"), argv[2]
    harness = int(argv[3]) if len(argv) > 3 else 1
    for _ in range(120):
        try:
            with urllib.request.urlopen(root + "/health", timeout=5) as f:
                if json.load(f).get("status") == "ok":
                    break
        except Exception:
            pass
        time.sleep(1)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(out, "w", encoding="utf-8") as fo:
        for task in TASKS:
            for attempt in (1, 2):
                log = []
                fb = None
                if attempt == 2:
                    if first["verified"]:
                        break
                    fb = hint(first["checker"])
                run = run_loop(task, http_model(root, log, harness), feedback=fb, harness=harness)
                p = self_check(root, task, run)
                fo.write(json.dumps({"task": task["id"], "attempt": attempt, "feedback": fb, "calls": log,
                                     "self_check_p_yes": p, "when": stamp, "harness": harness}) + "\n")
                fo.flush()
                if attempt == 1:
                    first = run
    print(f"agent12: runs written to {out}")


if __name__ == "__main__":
    main(sys.argv)

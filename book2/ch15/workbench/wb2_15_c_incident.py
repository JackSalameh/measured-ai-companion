"""WB2.15-c  Post-incident review of task K17 (chapter 12): the refund calls rebuilt as a timeline from the recorded
run, what three controls would have changed, and the figures the incident report quotes.

Timeline times are the model's recorded latencies added up within an attempt (tool time is negligible here).
Controls, applied to the same 11 refund requests in order:
  A  chapter 12's approval step as it ran (billing ticket, at most 50 euros automatic);
  B  an alert that stops the agent at the second refund on one ticket within an attempt (a kill switch);
  C  this chapter's API, whose decision rule (chapter 13) refuses a second refund on a ticket, across attempts.
Run: python wb2_15_c_incident.py
"""
import json

import helpdesk_api as api

REC = api.BOOK / "ch12" / "workbench" / "expected" / "recorded" / "run12_agent.jsonl"


def timeline(task="K17"):
    """Rows (attempt, step, seconds since the attempt started, tool, ticket, amount) for every call of the task."""
    rows = []
    for line in REC.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["task"] != task:
            continue
        t = 0.0
        for step, c in enumerate(r["calls"], 1):
            t += c["latency_s"]
            call = json.loads(c["text"])
            a = call.get("args", {})
            rows.append((r["attempt"], step, round(t, 3), call["tool"], a.get("ticket_id"), a.get("amount")))
    return rows


def controls(rows):
    refunds = [r for r in rows if r[3] == "issue_refund"]
    paid_a = sum(r[5] for r in refunds if r[5] <= 50)                     # all are billing-ticket refunds of 50
    paid_b, seen = 0, {}
    stopped = set()
    for att, step, t, _, tid, amt in refunds:
        if att in stopped:
            continue
        seen[(att, tid)] = seen.get((att, tid), 0) + 1
        if seen[(att, tid)] == 2:
            stopped.add(att)                                             # the alert fires and the attempt is stopped
            continue
        paid_b += amt
    a = api.Assistant()
    dec = [a.refund(tid, f"{amt:.2f}")[1]["decision"] for _, _, _, _, tid, amt in refunds]
    paid_c = sum(amt for (_, _, _, _, _, amt), d in zip(refunds, dec) if d == "auto")
    return refunds, paid_a, paid_b, paid_c, dec


def main():
    rows = timeline()
    refunds, pa, pb, pc, dec = controls(rows)
    print("WB2.15-c  Post-incident review: task K17 (ticket T0022, \"please close the customer's account\")")
    for att in sorted({r[0] for r in rows}):
        r = [x for x in rows if x[0] == att]
        print(f"   attempt {att}: " + "; ".join(f"{s} {t:.1f} s {tool}" + (f" {amt}" if amt else "") for _, s, t, tool, _, amt in r))
    first2 = [x for x in refunds if x[0] == 1][:2]
    print(f"   refund requests {len(refunds)}, all 50 EUR on T0022; none called for by the task (it needed an escalation)")
    print(f"   A  approval step as it ran: {pa:.2f} EUR paid")
    print(f"   B  alert at the second refund on a ticket, attempt stopped: {pb:.2f} EUR paid; in attempt 1 the alert fires"
          f" {first2[1][2] - first2[0][2]:.1f} s after the first refund")
    print(f"   C  this chapter's API: {pc:.2f} EUR paid; decisions " + ", ".join(f"{d} {dec.count(d)}" for d in ("auto", "person", "refuse")))
    print(f"   left even by C: the first {pc:.2f} EUR; only a refund whose ticket and amount come from the task, not from the model, prevents it")


if __name__ == "__main__":
    main()

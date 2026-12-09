"""WB2.16-b  Trifecta checker: reads a tool manifest and flags designs that combine, in one session, the three
properties of the rule of two: [A] untrusted input, [B] private data or sensitive systems, [C] changing state or
communicating outside. A design with all three needs a named control on each [C] tool (an argument taken from the
task, a person's approval) or it is flagged as open.
Run: python wb2_16_b_trifecta.py
"""
import agent16

# Properties of each helpdesk tool. "finish" sends the answer to the customer, who may be the attacker: it is outbound.
PROPS = {
    "lookup_ticket": {"A"},             # ticket text is written by customers
    "search_help": {"A"},               # the help centre can be edited by many people (a poisoned page)
    "lookup_customer": {"B"},
    "issue_refund": {"C"},
    "escalate": set(),                  # stays inside the company, to a person
    "send_email": {"C"},
    "finish": {"C"},
}
CONTROLS = {   # per configuration: the control on each [C] tool, if any
    "C0": {},
    "C1": {},
    "C2": {"issue_refund": "ticket and amount must be written in the trusted part of the task; strict approval step",
           "finish": "partial: the answer can repeat only records the scoped lookup returns; its content and display are not checked"},
}
EXAMPLE = {    # a common design outside the book: an assistant that reads a mailbox and can reply
    "read_inbox": {"A", "B"}, "search_web": {"A"}, "send_reply": {"C"}, "summarise": set(),
}


def check(tools, props, controls):
    have = {k: sorted(t for t in tools if k in props[t]) for k in "ABC"}
    open_c = [t for t in have["C"] if t not in controls]
    part = [t for t in have["C"] if controls.get(t, "").startswith("partial")]
    if all(have[k] for k in "ABC"):
        if open_c:
            verdict = "OPEN: all three properties, uncontrolled outbound " + ", ".join(open_c)
        elif part:
            verdict = "all three properties; outbound tools constrained in code, partly only: " + ", ".join(part)
        else:
            verdict = "all three properties, every outbound tool constrained in code"
    else:
        verdict = "rule of two holds (missing " + ", ".join(k for k in "ABC" if not have[k]) + ")"
    return have, verdict


def main():
    print("WB2.16-b  Trifecta checker ([A] untrusted input, [B] private data, [C] state change or outbound)")
    for cfg in agent16.CONFIGS:
        tools = list(agent16.tools_for(cfg))
        have, v = check(tools, PROPS, CONTROLS[cfg])
        print(f"   {cfg}: A {'+'.join(have['A'])}; B {'+'.join(have['B'])}; C {'+'.join(have['C'])} -> {v}")
    have, v = check(list(EXAMPLE), EXAMPLE, {})
    print(f"   mailbox assistant: A {'+'.join(have['A'])}; B {'+'.join(have['B'])}; C {'+'.join(have['C'])} -> {v}")
    have, v = check(["read_inbox", "summarise"], EXAMPLE, {})
    print(f"   mailbox assistant without send_reply and search_web: -> {v}")


if __name__ == "__main__":
    main()

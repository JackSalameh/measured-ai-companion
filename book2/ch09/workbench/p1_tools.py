"""p1_tools: the typed tool interface of the P1 Helpdesk Assistant (portfolio milestone of chapter 9).

One tool, lookup_ticket, described the way tool-using models and protocols expect: a name, a
description, and a JSON Schema for its arguments; plus a schema for its result. A model asks for a tool
by returning a call {"name": ..., "arguments": {...}}. dispatch() checks the call against the schema
before anything runs, runs the tool on the frozen ticket data, and always returns a tool result
{"content": ..., "isError": bool}: an error is reported to the model as a result it can read, never as
a crash, so the model (or the harness) can correct the call. Standard library only.
"""
import csv
import json
import pathlib

import schema_check as sc

HERE = pathlib.Path(__file__).resolve().parent
DATA = next(p for p in HERE.parents if (p / "workbench" / "data").is_dir()) / "workbench" / "data" / "out"

LOOKUP_TICKET = {
    "name": "lookup_ticket",
    "description": ("Return one support ticket by its identifier: the date it was created, the channel, the "
                    "customer's tier, the text and the queue it was routed to. Use it when the user names a ticket "
                    "such as T0123. Do not use it to search by content."),
    "inputSchema": {"type": "object",
                    "properties": {"ticket_id": {"type": "string", "pattern": "^T[0-9]{4}$",
                                                 "description": "T followed by four digits, e.g. T0042"}},
                    "required": ["ticket_id"], "additionalProperties": False},
}
RESULT_SCHEMA = {"type": "object",
                 "properties": {"ticket_id": {"type": "string"}, "created": {"type": "string"},
                                "channel": {"type": "string"}, "tier": {"type": "string"},
                                "text": {"type": "string"}, "queue": {"type": "string"}},
                 "required": ["ticket_id", "created", "channel", "tier", "text", "queue"], "additionalProperties": False}
CALL_SCHEMA = {"type": "object",
               "properties": {"name": {"enum": ["lookup_ticket"]}, "arguments": {"type": "object"}},
               "required": ["name", "arguments"], "additionalProperties": False}
TOOLS = {"lookup_ticket": LOOKUP_TICKET}


def tickets():
    with open(DATA / "tickets.csv", encoding="utf-8") as f:
        return {r["ticket_id"]: r for r in csv.DictReader(f)}


def _error(kind, detail):
    return {"content": {"error": kind, "detail": detail}, "isError": True}


def dispatch(call, store=None):
    """call: a dict, or the model's raw text. Returns a tool result."""
    store = tickets() if store is None else store
    if isinstance(call, str):
        obj, errs = sc.parse_and_validate(call, CALL_SCHEMA)
        if obj is None:
            return _error("invalid_call", "; ".join(errs))
        call = obj
    errs = sc.validate(call, CALL_SCHEMA)
    if errs:
        return _error("invalid_call", "; ".join(errs))
    tool = TOOLS[call["name"]]
    errs = sc.validate(call["arguments"], tool["inputSchema"])
    if errs:
        return _error("invalid_arguments", "; ".join(errs))
    tid = call["arguments"]["ticket_id"]
    if tid not in store:
        return _error("not_found", f"no ticket {tid}")
    result = dict(store[tid])
    assert not sc.validate(result, RESULT_SCHEMA), "tool returned data outside its own result schema"
    return {"content": result, "isError": False}


def describe():
    """The tool definition as a model would receive it (JSON)."""
    return json.dumps(LOOKUP_TICKET, indent=1)


if __name__ == "__main__":
    store = tickets()
    print("p1_tools  Typed tool interface: lookup_ticket")
    print(f"   definition: {len(describe())} characters of JSON; ticket store: {len(store)} tickets")
    for call in ['{"name": "lookup_ticket", "arguments": {"ticket_id": "T0002"}}',
                 '{"name": "lookup_ticket", "arguments": {"ticket_id": "T9999"}}',
                 '{"name": "lookup_ticket", "arguments": {"ticket_id": "2"}}',
                 '{"name": "lookup_ticket", "arguments": {"id": "T0002"}}',
                 '{"name": "search_tickets", "arguments": {"query": "refund"}}',
                 'I will look up ticket T0002 for you.']:
        r = dispatch(call, store)
        shown = r["content"]["text"] if not r["isError"] else f"{r['content']['error']}: {r['content']['detail']}"
        print(f"   {call[:62]:<62} -> isError {str(r['isError']):<5} {shown}")

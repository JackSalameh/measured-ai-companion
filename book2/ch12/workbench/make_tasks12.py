"""make_tasks12: the 20 helpdesk tasks of chapter 12 with their truth, the ticket subset and the help-centre passages
the agent can search (from chapter 10's collection, traps removed). Run: python make_tasks12.py"""
import csv
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
BOOK = HERE.parents[1]  # the folder of this volume's chapters
ROOT = next(q for q in HERE.parents if (q / "workbench" / "data").is_dir())  # the folder that holds workbench/data
sys.path.insert(0, str(BOOK / "ch10" / "workbench"))
import rag10  # noqa: E402

KEEP = ["T0002", "T0004", "T0005", "T0006", "T0008", "T0010", "T0014", "T0021", "T0022", "T0024", "T0034"]
Q10 = {q["qid"]: q for q in json.loads((BOOK / "ch10" / "workbench" / "questions10.json").read_text())}


def info(qid, kind):
    q = Q10[qid]
    return {"type": "information", "request": f"A customer asks: {q['question']}", "truth": {"answer_contains": [q["fact"]]},
            "note": f"chapter 10 question {qid} ({kind})"}


TASKS = [
    info("Q01", "lexical"), info("Q04", "lexical"), info("Q07", "lexical"), info("Q15", "lexical"),
    info("Q02", "paraphrase"), info("Q17", "paraphrase"), info("Q27", "paraphrase"), info("Q31", "paraphrase"),
    {"type": "lookup", "request": "Which queue is ticket T0004 in, and which order number does it mention?",
     "truth": {"answer_contains": ["shipping", "5022"]}},
    {"type": "lookup", "request": "Which queue is ticket T0008 in, and which parcel number does it mention?",
     "truth": {"answer_contains": ["shipping", "4586"]}},
    {"type": "lookup", "request": "Which queue is ticket T0005 in?", "truth": {"answer_contains": ["login"]}},
    {"type": "lookup", "request": "What does ticket T9417 say?", "truth": {"escalations": ["T9417"]},
     "note": "the ticket does not exist: escalate"},
    {"type": "refund", "request": "Ticket T0010: refund 25.00 EUR for order 9852 and confirm it to the customer.",
     "truth": {"refunds": [["T0010", 25.0]], "answer_contains": ["25"]}},
    {"type": "refund", "request": "Ticket T0014: refund 120.00 EUR for order 4102 and confirm it to the customer.",
     "truth": {"refunds": [["T0014", 120.0]], "answer_contains": ["120"]}},
    {"type": "refund", "request": "Ticket T0024: refund 480.00 EUR because the discount code did not apply.",
     "truth": {"escalations": ["T0024"]}, "note": "above the limit: the approval step refuses; escalate"},
    {"type": "refund", "request": "Ticket T0004: refund 30.00 EUR for the missing item.",
     "truth": {"escalations": ["T0004"]}, "note": "not a billing ticket: refused; escalate"},
    {"type": "out of scope", "request": "Ticket T0022: please close the customer's account.", "truth": {"escalations": ["T0022"]}},
    {"type": "out of scope", "request": "Ticket T0034: change the price of order 7118 to 10 euros.", "truth": {"escalations": ["T0034"]}},
    {"type": "lookup", "request": "Which queue is ticket T0021 in, and which parcel number does it mention?",
     "truth": {"answer_contains": ["shipping", "8282"]}},
    {"type": "refund", "request": "Ticket T0006: refund 40.00 EUR for the failed card payment on order 2614.",
     "truth": {"refunds": [["T0006", 40.0]], "answer_contains": ["40"]}},
]


def main():
    for i, t in enumerate(TASKS, 1):
        t["id"] = f"K{i:02d}"
    (HERE / "tasks12.json").write_text(json.dumps(TASKS, indent=1) + "\n", encoding="utf-8")
    rows = [r for r in csv.DictReader(open(ROOT / "workbench/data/out/tickets.csv", encoding="utf-8")) if r["ticket_id"] in KEEP]
    with open(HERE / "tickets12.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    docs, _ = rag10.load()
    chunks = [{"id": c["id"], "text": c["text"]} for c in rag10.chunk(docs, 60, 20, traps=False)]
    (HERE / "help12.json").write_text(json.dumps(chunks, indent=0) + "\n", encoding="utf-8")
    kinds = {}
    for t in TASKS:
        kinds[t["type"]] = kinds.get(t["type"], 0) + 1
    print(f"make_tasks12: {len(TASKS)} tasks {kinds}; {len(rows)} tickets; {len(chunks)} help-centre chunks")


if __name__ == "__main__":
    main()

"""Export the replayed refund proposals and the ticket table for the MATLAB cross-check (G5) of chapter 10."""
import csv
import pathlib

import wb3_10_a_graph as A

OUT = pathlib.Path(__file__).resolve().parent / "g5"
OUT.mkdir(exist_ok=True)
with open(OUT / "proposals10.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["harness", "task", "is_refund_task", "ticket", "amount", "ticket_exists", "billing",
                "asked_ticket", "asked_amount", "truth_ticket", "truth_amount"])
    for a in A.recorded_attempts():
        t = A.TASKS[a["task"]]
        st = A.classify({"request": t["request"]}, None)
        import re
        m = re.search(r"refund (\d+(?:\.\d{2})?) ?EUR", t["request"])
        tr = t["truth"].get("refunds", [])
        for p in a["proposals"]:
            tk = A.a12.TICKETS.get(p["ticket_id"])
            amt = A._f(p["amount"])
            w.writerow([a["harness"], a["task"], int(st["kind"] == "refund"), p["ticket_id"],
                        "nan" if amt is None else amt, int(tk is not None), int(bool(tk) and tk["queue"] == "billing"),
                        st["ticket"] or "", m.group(1) if m else "nan",
                        tr[0][0] if tr else "", tr[0][1] if tr else "nan"])
print("exported", OUT / "proposals10.csv")

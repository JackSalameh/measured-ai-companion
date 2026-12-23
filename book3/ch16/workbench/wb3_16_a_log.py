"""WB3.16-a: a hash-chained evidence log for the P3 month-end, then seven kinds of change tested in eight ways.

Run after wb3_16_b_repro.py, which builds out/p3_package. The log records who did what, when, with which files.
Times are fixed, so the output is the same at every run.
"""
import copy
import pathlib

import evlog16 as ev

H = pathlib.Path(__file__).resolve().parent
PKG = H / "out" / "p3_package"


def work_files():
    """The AI drafts and the reviewer's decisions, written as files so that the log can hold their digests.
    The drafts here are placeholders (the recorded text of a real run would be kept the same way); the review
    marks two drafts rejected and corrected, as entry 4 says."""
    import csv
    rows = list(csv.DictReader(open(PKG / "outputs" / "difference_report.csv", encoding="utf-8")))
    w = PKG / "work"
    w.mkdir(exist_ok=True)
    with open(w / "ai_drafts.csv", "w", newline="", encoding="utf-8") as f:
        c = csv.writer(f, lineterminator="\n")
        c.writerow(["line", "rule", "entry_id", "bank_ids", "draft"])
        for i, r in enumerate(rows, 1):
            c.writerow([i, r["rule"], r["entry_id"], r["bank_ids"], f"[recorded model output for line {i}]"])
    with open(w / "review.csv", "w", newline="", encoding="utf-8") as f:
        c = csv.writer(f, lineterminator="\n")
        c.writerow(["line", "decision", "note"])
        for i, r in enumerate(rows, 1):
            bad = r["rule"] in ("R3 split", "R4 key, amount differs")
            c.writerow([i, "rejected, corrected" if bad else "accepted",
                        "draft stated the wrong cause; corrected from the bank lines" if bad else ""])
    return w / "ai_drafts.csv", w / "review.csv"


def build():
    drafts, review = work_files()
    log = []
    ev.append(log, "2027-01-04T09:02", "data steward", "received ledger extract and bank statement for 2026",
              [PKG / "inputs" / "ledger.csv", PKG / "inputs" / "bank_statement.csv"], root=PKG)
    ev.append(log, "2027-01-04T09:15", "analyst", "ran p3_month_end.py (reconciliation rules R1-R4, tolerance 5 days)",
              [PKG / "recon6.py", PKG / "p3_month_end.py", PKG / "outputs" / "difference_report.csv",
               PKG / "outputs" / "summary.txt"], root=PKG)
    ev.append(log, "2027-01-04T10:40", "analyst", "AI assistant drafted an explanation for each of the 21 lines "
              "not matched by key; every draft marked as a draft", [drafts], root=PKG,
              ai_tool={"model": "ledger-assistant 1.2 (fictional)", "temperature": 0, "prompt_version": "p3-explain-v3"})
    ev.append(log, "2027-01-04T14:05", "reviewer", "checked each drafted explanation against the bank lines; "
              "2 drafts rejected (wrong cause stated), corrected by hand", [review], root=PKG)
    ev.append(log, "2027-01-05T08:30", "controller", "approved the reconciliation and the 12 bank fees for posting",
              [PKG / "manifest.json"], root=PKG)
    return log


def main():
    log = build()
    head = log[-1]["hash"]
    out = H / "out" / "p3_evidence_log.jsonl"
    ev.save(log, out)
    print("Part 1. P3 month-end evidence log")
    print(f"  entries: {len(log)}; artifacts logged: {sum(len(e['artifacts']) for e in log)}; head {head[:16]}")
    print(f"  verify (chain, head, files): {len(ev.verify(ev.load(out), head=head, root=PKG))} problems")
    print("Part 2. Tampering")
    cases = []
    t = copy.deepcopy(log)
    t[3]["action"] = t[3]["action"].replace("2 drafts rejected", "0 drafts rejected")
    cases.append(("edit a field (entry 4)", t, head))
    t = copy.deepcopy(log)
    t[3]["action"] = t[3]["action"].replace("2 drafts rejected", "0 drafts rejected")
    t[3]["hash"] = ev.entry_hash(t[3])
    cases.append(("edit and recompute that entry's hash", t, head))
    t = copy.deepcopy(log)
    del t[2]
    cases.append(("delete an entry (entry 3)", t, head))
    t = copy.deepcopy(log)
    t[1], t[2] = t[2], t[1]
    cases.append(("swap entries 2 and 3", t, head))
    t = copy.deepcopy(log)[:-1]
    cases.append(("cut the last entry, chain only", t, None))
    cases.append(("cut the last entry, head checked", t, head))
    for name, t, h in cases:
        errs = ev.verify(t, head=h)
        first = errs[0] if errs else "not detected"
        print(f"  {name:40s} {'detected' if errs else 'NOT detected':12s} {first}")
    rebuilt = []
    for e in log[:3]:
        rebuilt.append(copy.deepcopy(e))
    for e in log[3:]:
        x = copy.deepcopy(e)
        if x["seq"] == 4:
            x["action"] = x["action"].replace("2 drafts rejected", "0 drafts rejected")
        x["prev"] = rebuilt[-1]["hash"]
        x["hash"] = ev.entry_hash(x)
        rebuilt.append(x)
    print(f"  {'rewrite entries 4-5 with a new chain':40s} "
          f"{'detected' if ev.verify(rebuilt, head=head) else 'NOT detected':12s} "
          f"{(ev.verify(rebuilt, head=head) or ['chain valid; only the recorded head exposes it'])[0]}")
    f = PKG / "outputs" / "summary.txt"
    keep = f.read_bytes()
    f.write_bytes(keep.replace(b"bank only", b"bank only ", 1))
    errs = ev.verify(log, head=head, root=PKG)
    f.write_bytes(keep)
    print(f"  {'change a logged output file':40s} {'detected' if errs else 'NOT detected':12s} {errs[0] if errs else ''}")


if __name__ == "__main__":
    main()

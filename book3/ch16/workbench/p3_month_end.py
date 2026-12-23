"""P3 month-end reconciliation as a packaged job (chapter 16, Volume III). Reads inputs/, writes outputs/.
Uses recon6.py, Volume II chapter 6's reconciliation rules, copied into the package unchanged."""
import csv
import pathlib

import recon6

out = pathlib.Path("outputs")
out.mkdir(exist_ok=True)
ledger, bank = recon6.load(pathlib.Path("inputs/ledger.csv"), pathlib.Path("inputs/bank_statement.csv"))
pairs, report, comp = recon6.reconcile(ledger, bank, days=5)
rows = sorted((rule, eid or "", ",".join(sorted(b)), note) for rule, eid, b, note in pairs if rule != "R1 key")
with open(out / "difference_report.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["rule", "entry_id", "bank_ids", "note"])
    w.writerows(rows)
with open(out / "summary.txt", "w", encoding="utf-8") as f:
    for rule in sorted(report):
        f.write(f"{rule}: {report[rule]}\n")

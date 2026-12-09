"""Write the two CSV files that wb2_6_check.m reads: the payments and the series ledger's debit amounts."""
import csv
import pathlib

import gen6

gen6.write()
rows = list(csv.DictReader((gen6.OUT / "payments.csv").open(encoding="utf-8")))
led = [r["debit"] for r in csv.DictReader(gen6.LEDGER.open(encoding="utf-8")) if float(r["debit"]) > 0]
for d in (gen6.OUT, pathlib.Path("/mnt/user-data/outputs/matlab")):
    if not d.parent.exists():
        continue
    d.mkdir(exist_ok=True)
    with (d / "ch6_payments.csv").open("w", encoding="utf-8") as f:
        f.write("amount,hour,planted\n")
        for r in rows:
            f.write(f"{r['amount']},{r['hour']},{1 if r['planted'] else 0}\n")
    with (d / "ch6_ledger_debits.csv").open("w", encoding="utf-8") as f:
        f.write("debit\n" + "\n".join(led) + "\n")
print("written ch6_payments.csv and ch6_ledger_debits.csv")

"""Chapter 6 (Volume II) data, all fictional and seeded. Run: python gen6.py (writes out/*.csv).

1. bank_statement.csv (seed 6601): the bank's view of Alder and Finch Trading's account 1000 for 2026, built
   from the frozen series ledger (workbench/data/out/ledger.csv, P3). Each ledger bank line appears with a value
   date 0 to 3 days later and a reference "REF <entry_id>". Planted, for reconciliation:
     - one payment is absent from the bank (not yet cleared: the last supplier payment of the year);
     - one receipt carries two transposed digits in its amount;
     - one receipt arrives in two parts on the same day;
     - four references are missing and two are mistyped;
     - twelve monthly bank fees exist only at the bank.
2. payments.csv (seed 6602): 5,000 supplier payments with amount and posting hour, lognormal amounts (median
   EUR 800, log-sd 1.2) and hours 8 to 18; then 40 planted anomalies (ground truth in column 'planted'):
     15 amounts 20 to 40 times larger (kind 'large'); 15 normal amounts posted between 0 and 5 h (kind 'night');
     10 amounts between 9,900 and 9,999 in business hours, just under an approval limit of 10,000 (kind 'limit').
"""
import csv
import datetime as dt
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = next(q for q in pathlib.Path(__file__).resolve().parents if (q / "workbench" / "data").is_dir())  # the folder that holds workbench/data
sys.path.insert(0, str(ROOT / "workbench" / "data"))
from rng import Rng  # noqa: E402

LEDGER = ROOT / "workbench" / "data" / "out" / "ledger.csv"
OUT = HERE / "out"


def ledger_bank():
    rows = [r for r in csv.DictReader(LEDGER.open(encoding="utf-8")) if r["account"] == "1000"]
    return [dict(entry_id=r["entry_id"], date=r["date"], description=r["description"],
                 amount=round(float(r["debit"]) - float(r["credit"]), 2)) for r in rows]


def _d(s):
    y, m, d = map(int, s.split("-"))
    if m == 2 and d > 28:                       # the planted impossible date 2026-02-30 is booked by the bank on 28 Feb
        d = 28
    return dt.date(y, m, d)


def bank_statement():
    g = Rng(6601)
    led = ledger_bank()
    pays = [r for r in led if r["amount"] < 0 and r["description"] == "Supplier payment"]
    absent = pays[-1]["entry_id"]
    recs = [r for r in led if r["amount"] > 0]
    outs = [r for r in led if r["amount"] < 0]
    transposed = recs[30]["entry_id"]
    split = recs[55]["entry_id"]
    noref = {recs[10]["entry_id"], recs[70]["entry_id"], outs[20]["entry_id"], outs[60]["entry_id"]}
    badref = {recs[40]["entry_id"]: "J" + recs[40]["entry_id"][1:][::-1], outs[40]["entry_id"]: outs[40]["entry_id"][:-2] + outs[40]["entry_id"][-1] + outs[40]["entry_id"][-2]}
    out, seen = [], set()
    for r in led:
        if r["entry_id"] in seen or r["entry_id"] == absent:
            continue
        seen.add(r["entry_id"])
        vd = _d(r["date"]) + dt.timedelta(days=g.index(4))
        ref = "" if r["entry_id"] in noref else "REF " + badref.get(r["entry_id"], r["entry_id"])
        amt = r["amount"]
        if r["entry_id"] == transposed:
            s = f"{amt:.2f}"
            i = next(k for k in range(len(s) - 1) if s[k].isdigit() and s[k + 1].isdigit() and s[k] != s[k + 1])
            amt = float(s[:i] + s[i + 1] + s[i] + s[i + 2:])
        if r["entry_id"] == split:
            first = round(amt * 0.4, 2)
            out.append([vd.isoformat(), ref, f"{first:.2f}"])
            out.append([vd.isoformat(), ref, f"{amt - first:.2f}"])
            continue
        out.append([vd.isoformat(), ref, f"{amt:.2f}"])
    for m in range(1, 13):
        out.append([dt.date(2026, m, 28).isoformat(), "BANK FEE", "-12.50"])
    out.sort(key=lambda r: (r[0], r[1], r[2]))
    rows = [[f"B{n:04d}"] + r for n, r in enumerate(out, 1)]
    plant = dict(absent=absent, transposed=transposed, split=split, noref=sorted(noref), badref=badref)
    return rows, plant


def payments():
    g = Rng(6602)
    rows = []
    for i in range(5000):
        amt = round(math.exp(math.log(800) + 1.2 * g.normal()), 2)
        rows.append([amt, 8 + g.index(11), ""])
    for k in range(40):
        i = g.index(len(rows))
        base = rows[i][0]
        if k < 15:
            rows.append([round(base * g.uniform(20, 40), 2), 8 + g.index(11), "large"])
        elif k < 30:
            rows.append([base, g.index(6), "night"])
        else:
            rows.append([round(g.uniform(9900, 9999.99), 2), 8 + g.index(11), "limit"])
    order = list(range(len(rows)))
    for i in range(len(order) - 1, 0, -1):                       # Fisher-Yates with the series generator
        j = g.index(i + 1)
        order[i], order[j] = order[j], order[i]
    return [[f"P{n:05d}"] + rows[k] for n, k in enumerate(order, 1)]


def write():
    OUT.mkdir(exist_ok=True)
    rows, plant = bank_statement()
    with (OUT / "bank_statement.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["bank_id", "value_date", "reference", "amount"])
        w.writerows(rows)
    pr = payments()
    with (OUT / "payments.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["payment_id", "amount", "hour", "planted"])
        w.writerows(pr)
    return len(rows), len(pr), plant


if __name__ == "__main__":
    nb, npay, plant = write()
    print(f"bank_statement.csv {nb} rows; payments.csv {npay} rows; planted: {plant}")

"""recon6: reconcile two tables by key and by amount under tolerance rules (chapter 6, Volume II).

Rules, applied in order; each row is used at most once.
  R1 key:      reference equals entry_id, amounts equal to the cent, value date 0 to `days` days after booking.
  R2 amount:   no usable key; amounts equal to the cent, date within tolerance, and exactly one candidate on each side.
  R3 split:    one ledger line equals the sum of two bank lines with the same reference and value date.
  R4 key, amount differs: reference equals entry_id but the amounts differ; reported with the difference, and
               marked 'possible transposition' when the difference in cents is a multiple of 9.
  R3 and R4 are tried in that order for each keyed ledger line still open.
  Left over:   ledger only, bank only.
Matching uses dictionaries (hash tables), so the work grows with the number of rows, not with their product.
"""
import csv
import datetime as dt
from collections import defaultdict


def _date(s):
    y, m, d = map(int, s.split("-"))
    return dt.date(y, m, min(d, 28) if m == 2 else d)


def cents(x):
    return int(round(float(x) * 100))


def reconcile(ledger, bank, days=5):
    """ledger: dicts entry_id, date, amount; bank: dicts bank_id, value_date, reference, amount.
    Returns (pairs, report, comparisons): pairs = list of (rule, entry_id or None, [bank_ids], note)."""
    L = {r["entry_id"] + "#" + str(i): r for i, r in enumerate(ledger)}
    B = {r["bank_id"]: r for r in bank}
    free_l, free_b = set(L), set(B)
    comparisons = 0

    def in_window(l, b):
        lag = (_date(b["value_date"]) - _date(l["date"])).days
        return 0 <= lag <= days

    by_ref = defaultdict(list)
    for k, b in B.items():
        if b["reference"].startswith("REF "):
            by_ref[b["reference"][4:]].append(k)
    pairs = []
    for lk in sorted(L):                                            # R1
        l = L[lk]
        for bk in by_ref.get(l["entry_id"], []):
            comparisons += 1
            b = B[bk]
            if bk in free_b and cents(b["amount"]) == cents(l["amount"]) and in_window(l, b):
                pairs.append(("R1 key", l["entry_id"], [bk], ""))
                free_l.discard(lk), free_b.discard(bk)
                break
    by_amt_b, by_amt_l = defaultdict(list), defaultdict(list)       # R2
    for bk in free_b:
        by_amt_b[cents(B[bk]["amount"])].append(bk)
    for lk in free_l:
        by_amt_l[cents(L[lk]["amount"])].append(lk)
    for a in sorted(by_amt_l):
        for lk in sorted(by_amt_l[a]):
            cand = [bk for bk in by_amt_b.get(a, []) if bk in free_b and in_window(L[lk], B[bk])]
            comparisons += len(by_amt_b.get(a, []))
            rivals = [k for k in by_amt_l[a] if k in free_l and cand and in_window(L[k], B[cand[0]])]
            if len(cand) == 1 and len(rivals) == 1:
                ref = B[cand[0]]["reference"]
                pairs.append(("R2 amount", L[lk]["entry_id"], cand, f"bank reference '{ref or 'none'}'"))
                free_l.discard(lk), free_b.discard(cand[0])
    for lk in sorted(free_l):                                       # R3, then R4
        l = L[lk]
        for bk in by_ref.get(l["entry_id"], []):
            comparisons += 1
            if bk in free_b and in_window(l, B[bk]) and lk in free_l:
                same_ref = [k for k in by_ref[l["entry_id"]] if k in free_b and B[k]["value_date"] == B[bk]["value_date"]]
                if len(same_ref) == 2 and sum(cents(B[k]["amount"]) for k in same_ref) == cents(l["amount"]):
                    pairs.append(("R3 split", l["entry_id"], sorted(same_ref), "two bank lines, one entry"))
                    free_l.discard(lk), [free_b.discard(k) for k in same_ref]
                    break
                d = cents(B[bk]["amount"]) - cents(l["amount"])
                note = f"difference {d / 100:+.2f}" + (" (multiple of 9 cents: possible transposition)" if d % 9 == 0 else "")
                pairs.append(("R4 key, amount differs", l["entry_id"], [bk], note))
                free_l.discard(lk), free_b.discard(bk)
                break
    for lk in sorted(free_l):
        pairs.append(("ledger only", L[lk]["entry_id"], [], f"{float(L[lk]['amount']):.2f} on {L[lk]['date']}"))
    for bk in sorted(free_b):
        pairs.append(("bank only", None, [bk], f"{float(B[bk]['amount']):.2f} '{B[bk]['reference']}'"))
    report = defaultdict(int)
    for rule, *_ in pairs:
        report[rule] += 1
    return pairs, dict(report), comparisons


def load(ledger_path, bank_path):
    led = [r for r in csv.DictReader(open(ledger_path, encoding="utf-8")) if r["account"] == "1000"]
    ledger = [dict(entry_id=r["entry_id"], date=r["date"], amount=float(r["debit"]) - float(r["credit"])) for r in led]
    bank = list(csv.DictReader(open(bank_path, encoding="utf-8")))
    return ledger, bank

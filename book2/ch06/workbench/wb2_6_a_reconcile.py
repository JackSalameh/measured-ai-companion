"""WB2.6-a Reconcile at scale: the series ledger's bank account against the bank statement (chapter 6, Volume II).

Part 1. Difference report with the rules of recon6.py (date tolerance 5 days).
Part 2. Sensitivity to the date tolerance: 0, 1, 3, 5 and 10 days.
Part 3. Work: comparisons made by the dictionary method, against the n x m comparisons of comparing every pair.
"""
import gen6
import recon6

LEDGER = gen6.LEDGER
BANK = gen6.OUT / "bank_statement.csv"


def main():
    gen6.write()
    ledger, bank = recon6.load(LEDGER, BANK)
    pairs, report, comp = recon6.reconcile(ledger, bank, days=5)
    print("WB2.6-a. Reconcile at scale")
    print(f"Part 1. {len(ledger)} ledger lines on account 1000, {len(bank)} bank lines; date tolerance 5 days")
    for rule in ("R1 key", "R2 amount", "R3 split", "R4 key, amount differs", "ledger only", "bank only"):
        print(f"  {rule:24s} {report.get(rule, 0):4d}")
    print("  difference report (everything not matched by R1):")
    for rule, eid, bks, note in pairs:
        if rule == "R1 key" or (rule == "bank only" and "BANK FEE" in note):
            continue
        print(f"    {rule:24s} {eid or '-':6s} {','.join(bks) or '-':12s} {note}")
    fees = [p for p in pairs if p[0] == "bank only" and "BANK FEE" in p[3]]
    print(f"    bank only, 'BANK FEE': {len(fees)} lines of -12.50 (not listed one by one)")
    print("\nPart 2. Date tolerance (days): matched by R1 / R2 / left unmatched on either side")
    for d in (0, 1, 3, 5, 10):
        _, rep, _ = recon6.reconcile(ledger, bank, days=d)
        print(f"  {d:2d}: {rep.get('R1 key', 0):4d} {rep.get('R2 amount', 0):4d} {rep.get('ledger only', 0) + rep.get('bank only', 0):4d}")
    print(f"\nPart 3. Comparisons: dictionary method {comp:,}; every pair {len(ledger) * len(bank):,}")


if __name__ == "__main__":
    main()

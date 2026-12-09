"""WB2.11-b  Review-queue threshold and reconciliation (P3): which invoices go straight to the ledger and which go to
a person, chosen from the cost of an error against the cost of a review.

Confidence of an invoice (rules extractor on layout text, the record that would be booked):
    c = 1 if the record passes every validation rule, else 0;  plus  a / 8, where a (0 to 7) is the number of fields on
    which an independent extractor (the replayed model, layout text) gives the same normalised value. Dividing by 8,
    not 7, keeps every record that passes the rules above every record that fails them.
An invoice is booked automatically when c >= threshold; otherwise it goes to review, where a person corrects it.
Reconciliation: the extracted totals of the booked invoices are matched against a bookings list made from the truth
with nine planted differences (four invoices never booked, three totals booked with two digits swapped, two bookings
without an invoice). Run: python wb2_11_b_review.py
"""
import csv
import pathlib

import rules11 as r
import wb2_11_a_eval as ev

HERE = pathlib.Path(__file__).parent


def bookings(truth):
    """Bookings list with planted differences, chosen by position so that the choice is fixed and visible."""
    skip = {truth[i]["file"] for i in (11, 97, 180, 255)}
    swap = {truth[i]["file"] for i in (40, 150, 222)}
    out = []
    for t in truth:
        if t["file"] in skip:
            continue
        tot = t["total"]
        if t["file"] in swap:
            d = tot.replace(".", "")
            d = d[:-3] + d[-2] + d[-3] + d[-1] if d[-2] != d[-3] else d[:-4] + d[-3] + d[-4] + d[-2:]
            tot = f"{d[:-2]}.{d[-2:]}"
        out.append({"invoice_no": t["invoice_no"], "total": tot})
    out.append({"invoice_no": "ZZ-0001", "total": "1000.00"})
    out.append({"invoice_no": "ZZ-0002", "total": "2500.00"})
    return out, skip, swap


def confidence():
    """Confidence and wrongness of each invoice's booked record (rules extractor, layout text)."""
    truth, lines = ev.load()
    recs = {t["file"]: r.extract((HERE / "text_layout" / f"{t['file']}.txt").read_text(encoding="utf-8"), "layout") for t in truth}
    model = ev.model_records()
    conf, wrong, parts = {}, {}, {}
    for t in truth:
        rec, m = recs[t["file"]], model.get((t["file"], "layout"), {})
        agree = sum(r.normalise(f, rec.get(f)) == r.normalise(f, m.get(f)) for f in r.FIELDS)
        passed = 0 if r.validate(rec) else 1
        parts[t["file"]] = (passed, agree)
        conf[t["file"]] = passed + agree / 8
        wrong[t["file"]] = not ev.record_right(rec, t, lines)   # a wrong field or a wrong line-item row
    return truth, recs, conf, wrong, parts


def sweep(conf, wrong):
    """(threshold, automated, wrong among automated, reviews) for every threshold the score can take."""
    n = len(conf)
    levels = sorted({k / 8 for k in range(8)} | {1 + k / 8 for k in range(8)} | {2.0})   # 2.0: review everything
    table = []
    for th in levels:
        auto = [f for f in conf if conf[f] >= th - 1e-9]
        table.append((th, len(auto), sum(wrong[f] for f in auto), n - len(auto)))
    return table


def main():
    truth, recs, conf, wrong, _ = confidence()
    n = len(truth)
    print("WB2.11-b  Review queue and reconciliation")
    print(f"   invoices {n}; with a wrong field or line item (rules, layout text) {sum(wrong.values())}")
    print("1. threshold sweep: booked automatically, errors among them, reviews")
    table = sweep(conf, wrong)
    for th, a, e, rv in table:
        print(f"   threshold {th:.3f}: automated {a}/{n} ({a / n:.1%}), wrong among them {e} ({e / max(a, 1):.1%}), to review {rv}")
    print("2. cheapest threshold for a ratio of error cost to review cost (cost = reviews + ratio x automated errors)")
    for ratio in (1, 5, 20, 100):
        best = min(table, key=lambda x: (x[3] + ratio * x[2], x[2], x[0]))   # ties: fewer errors, then the lower threshold
        print(f"   ratio {ratio:>3}: threshold {best[0]:.3f}, automated {best[1]}, errors {best[2]}, reviews {best[3]},"
              f" cost {best[3] + ratio * best[2]} review units")
    one = [x for x in table if abs(x[0] - 1.0) < 1e-9][0]
    lo, hi = ev.cp(one[2], one[1])
    print(f"   at threshold 1.000: wrong among the booked {one[2]}/{one[1]} = {one[2] / one[1]:.3f}, 95% exact interval [{lo:.3f}, {hi:.3f}];"
          f" reviewing everything ({n} reviews) becomes cheaper than threshold 1.000 above a ratio of {(n - one[3]) / max(one[2], 1):.0f}")
    print("2b. held-out check: threshold chosen at ratio 20 on one half of the invoices (by position), applied to the other half")
    files = [t["file"] for t in truth]
    for a, b in ((0, 1), (1, 0)):
        fit = {f: conf[f] for f in files[a::2]}
        test = {f: conf[f] for f in files[b::2]}
        tab = sweep(fit, {f: wrong[f] for f in fit})
        th = min(tab, key=lambda x: (x[3] + 20 * x[2], x[2], x[0]))[0]
        auto = [f for f in test if test[f] >= th - 1e-9]
        e = sum(wrong[f] for f in auto)
        lo, hi = ev.cp(e, len(auto))
        print(f"   chosen on the {'even' if a == 0 else 'odd'} positions: threshold {th:.3f}; on the other half booked {len(auto)}/{len(test)},"
              f" wrong among them {e} [{lo:.3f}, {hi:.3f}], to review {len(test) - len(auto)}")
    book, skip, swap = bookings(truth)
    bmap = {b["invoice_no"]: b["total"] for b in book}
    print(f"3. reconciliation against {len(book)} bookings with 9 planted differences (4 not booked, 3 digits swapped, 2 without invoice)")
    for th in (0.0, 1.0, 1.875):
        exc_true = exc_false = 0
        booked_nos = set()
        for t in truth:
            booked_from = recs[t["file"]] if conf[t["file"]] >= th - 1e-9 else t   # reviewed records are corrected
            no = r.normalise("invoice_no", booked_from.get("invoice_no"))
            tot = r.normalise("total", booked_from.get("total"))
            booked_nos.add(no)
            exc = bmap.get(no) is None or r.normalise("total", bmap.get(no)) != tot
            real = t["file"] in skip or t["file"] in swap
            exc_true += exc and real
            exc_false += exc and not real
        orphans = [b["invoice_no"] for b in book if b["invoice_no"] not in booked_nos]
        planted = sum(o.startswith("ZZ-") for o in orphans)
        print(f"   threshold {th:.3f}: invoice-side differences found {exc_true}/7, bookings without invoice found {planted}/2;"
              f" false differences caused by extraction errors {exc_false + len(orphans) - planted}")

if __name__ == "__main__":
    main()

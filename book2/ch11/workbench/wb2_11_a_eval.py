"""WB2.11-a  Extraction evaluation at scale: 300 invoices, three layouts, one in four scanned; two text routes from
the same PDF (plain and layout text), a rule-based extractor and a small model (replayed), scored field by field
against the truth with exact intervals, and every error sorted by kind.

Run: python wb2_11_a_eval.py   (seconds; the model's answers are read from expected/recorded/run11_extract.jsonl)
"""
import csv
import json
import pathlib

from scipy import stats

import rules11 as r

HERE = pathlib.Path(__file__).parent
REC = HERE / "expected" / "recorded" / "run11_extract.jsonl"
CONF = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "S": "5", "B": "8"})
last_line = [""]
KINDS = ["missing", "spurious", "OCR confusion", "format", "wrong field", "other"]


def cp(x, n):
    lo = stats.beta.ppf(0.025, x, n - x + 1) if x else 0.0
    hi = stats.beta.ppf(0.975, x + 1, n - x) if x < n else 1.0
    return lo, hi


def load():
    truth = list(csv.DictReader(open(HERE / "truth11.csv", encoding="utf-8")))
    lines = list(csv.DictReader(open(HERE / "lines11.csv", encoding="utf-8")))
    return truth, lines


def model_records():
    out = {}
    for ln in REC.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            x = json.loads(ln)
            try:
                rec = json.loads(x["text"])
            except json.JSONDecodeError:
                rec = {}
            out[(x["file"], x["mode"])] = rec
    return out


def items_right(rec, file, lines):
    """True if the extracted line-item table equals the truth, row by row."""
    want = [(x["description"], x["qty"], x["unit_price"], x["amount"]) for x in lines if x["file"] == file]
    got = [(a, b, r.parse_amount(c), r.parse_amount(d)) for a, b, c, d in rec.get("items", [])]
    return got == want


def record_right(rec, t, lines):
    """A booked record is right when its seven fields and every line-item row are right."""
    return all(r.normalise(f, rec.get(f)) == r.normalise(f, t[f]) for f in r.FIELDS) and items_right(rec, t["file"], lines)


def kind(field, got, want, t):
    """The kind of one field error (got != want after normalisation)."""
    if want == "" and got != "":
        return "spurious"
    if got == "":
        return "missing"
    others = {r.normalise(f, t[f]) for f in r.FIELDS if f != field and t[f]}
    if got in others:
        return "wrong field"
    if got.startswith("?"):
        raw = got[1:].translate(CONF)
        return "OCR confusion" if r.normalise(field, raw) == want else "format"
    if got.translate(CONF) == want.translate(CONF):
        return "OCR confusion"
    return "other"


def score(name, recs, truth):
    """Field-level precision and recall over the 300 invoices, plus the error kinds."""
    tp = fp = fn = 0
    kinds = {k: 0 for k in KINDS}
    per_field = {}
    inv_ok = 0
    for t in truth:
        rec = recs[t["file"]]
        all_ok = True
        for f in r.FIELDS:
            got, want = r.normalise(f, rec.get(f)), r.normalise(f, t[f])
            pf = per_field.setdefault(f, [0, 0])
            if got == want:
                pf[0] += 1
                if want:
                    tp += 1
            else:
                all_ok = False
                pf[1] += 1
                kinds[kind(f, got, want, t)] += 1
                if got:
                    fp += 1
                if want:
                    fn += 1
        inv_ok += all_ok
    prec, rec_ = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    plo, phi = cp(tp, tp + fp)
    rlo, rhi = cp(tp, tp + fn)
    last_line[:] = [f"{tp}/{tp + fp}"]
    print(f"   {name:<26} precision {tp}/{tp + fp} = {prec:.3f} [{plo:.3f}, {phi:.3f}]; recall {tp}/{tp + fn} = {rec_:.3f}"
          f" [{rlo:.3f}, {rhi:.3f}]; invoices with every field right {inv_ok}/{len(truth)}")
    print("      errors by kind: " + "; ".join(f"{k} {v}" for k, v in kinds.items()) + ";  by field: "
          + ", ".join(f"{f} {pf[1]}" for f, pf in per_field.items() if pf[1]))
    return inv_ok


def main():
    truth, lines = load()
    print("WB2.11-a  Extraction evaluation at scale")
    n = len(truth)
    lay = {x: sum(t["layout"] == x for t in truth) for x in "ABC"}
    print(f"   {n} invoices: layouts A {lay['A']}, B {lay['B']}, C {lay['C']}; scanned {sum(t['scanned'] == '1' for t in truth)};"
          f" {len(r.FIELDS)} fields each, {sum(bool(t[f]) for t in truth for f in r.FIELDS)} non-empty field values")
    rules = {m: {t["file"]: r.extract((HERE / f"text_{m}" / f"{t['file']}.txt").read_text(encoding="utf-8"), m) for t in truth}
             for m in ("plain", "layout")}
    model = model_records()
    words = sum(isinstance(x, str) and x.strip().lower() in r.NO_VALUE for rec in model.values() for x in rec.values())
    print(f"   model answers: {len(model)}; values written as the text null, none or n/a (scored as empty): {words}")
    print("1. field-level precision and recall, 95% exact intervals")
    for m in ("plain", "layout"):
        score(f"rules, {m} text", rules[m], truth)
    for m in ("plain", "layout"):
        score(f"model, {m} text", {t["file"]: model.get((t["file"], m), {}) for t in truth}, truth)
    raw = sum(isinstance(x, str) and x.strip().lower() in r.NO_VALUE for (f_, m), rec in model.items() if m == "layout"
              for x in rec.values())
    tp, ext = (int(x) for x in __import__("re").search(r"(\d+)/(\d+)", last_line[0]).groups())
    print(f"   sensitivity: model, layout text, if the {raw} null-as-text values counted as wrong values: precision"
          f" {tp}/{ext + raw} = {tp / (ext + raw):.3f}")
    print("2. clean against scanned invoices (rules): invoices with every field right")
    for mode in ("plain", "layout"):
        for s, lab in (("0", "clean"), ("1", "scanned")):
            sub = [t for t in truth if t["scanned"] == s]
            ok = sum(all(r.normalise(f, rules[mode][t["file"]].get(f)) == r.normalise(f, t[f]) for f in r.FIELDS) for t in sub)
            lo, hi = cp(ok, len(sub))
            print(f"   {mode:<6} {lab:<8} {ok}/{len(sub)} = {ok / len(sub):.3f} [{lo:.3f}, {hi:.3f}]")
    print("3. table extraction (rules): invoices whose line items are all right, row by row")
    for m in ("plain", "layout"):
        ok = rows_ok = rows = 0
        for t in truth:
            want = [(x["description"], x["qty"], x["unit_price"], x["amount"]) for x in lines if x["file"] == t["file"]]
            got = [(a, b, r.parse_amount(c), r.parse_amount(d)) for a, b, c, d in rules[m][t["file"]]["items"]]
            ok += got == want
            rows += len(want)
            rows_ok += sum(g == w for g, w in zip(got, want))
        print(f"   {m:<7} text: tables fully right {ok}/{n}; rows right {rows_ok}/{rows}")
    print("3b. model: invoices with every field right, by layout (plain / layout text); paired test of the two texts")
    ok = {m: {t["file"]: all(r.normalise(f, model.get((t["file"], m), {}).get(f)) == r.normalise(f, t[f]) for f in r.FIELDS)
              for t in truth} for m in ("plain", "layout")}
    for lay in "ABC":
        sub = [t["file"] for t in truth if t["layout"] == lay]
        bl = sum(ok["layout"][f] and not ok["plain"][f] for f in sub)
        cl = sum(ok["plain"][f] and not ok["layout"][f] for f in sub)
        print(f"   layout {lay}: {sum(ok['plain'][f] for f in sub)}/{len(sub)} from plain text, {sum(ok['layout'][f] for f in sub)}/{len(sub)} from layout text;"
              f" exploratory exact McNemar p = {stats.binomtest(min(bl, cl), bl + cl).pvalue:.2g}")
    b = sum(ok["layout"][f] and not ok["plain"][f] for f in ok["plain"])
    c = sum(ok["plain"][f] and not ok["layout"][f] for f in ok["plain"])
    print(f"   right only from layout text {b}, only from plain text {c}; exact McNemar p = {stats.binomtest(min(b, c), b + c).pvalue:.3f}")
    lat = {}
    for ln in REC.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            x = json.loads(ln)
            lat.setdefault(x["mode"], []).append(x["latency_s"])
    print("   model latency per invoice: " + ", ".join(f"{m} text mean {sum(v) / len(v):.2f} s" for m, v in lat.items()))
    print("3c. model errors by layout and kind (plain text / layout text)")
    for lay in "ABC":
        cnt = {m: {k: 0 for k in KINDS} for m in ("plain", "layout")}
        for t in truth:
            if t["layout"] != lay:
                continue
            for m in ("plain", "layout"):
                rec = model.get((t["file"], m), {})
                for f in r.FIELDS:
                    got, want = r.normalise(f, rec.get(f)), r.normalise(f, t[f])
                    if got != want:
                        cnt[m][kind(f, got, want, t)] += 1
        print(f"   layout {lay}: " + "; ".join(f"{k} {cnt['plain'][k]}/{cnt['layout'][k]}" for k in KINDS))
    for m in ("plain", "layout"):
        sp = [r.normalise("po_number", model.get((t["file"], m), {}).get("po_number")) for t in truth if not t["po_number"]]
        sp = [x for x in sp if x]
        print(f"   {m} text: purchase order filled where there is none {len(sp)}, of which taken from the buyer's address "
              f"{sum('Harbourtown' in x or 'Quay Street' in x for x in sp)}")
    print("4. validation rules on the rules extractor's records (layout text): which records fail, and are they wrong?")
    fail = [t for t in truth if r.validate(rules["layout"][t["file"]])]
    wrong_f = [t for t in truth if not all(r.normalise(f, rules["layout"][t["file"]].get(f)) == r.normalise(f, t[f]) for f in r.FIELDS)]
    wrong = [t for t in truth if not record_right(rules["layout"][t["file"]], t, lines)]
    caught = sum(t in fail for t in wrong)
    print(f"   records failing a rule {len(fail)}; records with a wrong field {len(wrong_f)}; records with a wrong field or line item"
          f" {len(wrong)}, of which caught by a rule {caught}; wrong but passing every rule {len(wrong) - caught};"
          f" failing a rule but right {len(fail) - caught}")


if __name__ == "__main__":
    main()

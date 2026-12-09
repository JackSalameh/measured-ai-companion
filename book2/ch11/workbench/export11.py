"""Export the normalised extracted values and the truth for the MATLAB check (wb2_11_check.m), so that the scoring,
the intervals and the threshold choice are recomputed independently of wb2_11_a_eval.py and wb2_11_b_review.py.
Writes expected/extracted11.csv: file, route, field, got, want; and expected/confidence11.csv: file, conf, wrong.
Run: python export11.py
"""
import csv
import pathlib

import rules11 as r
import wb2_11_a_eval as ev
import wb2_11_b_review as rv

HERE = pathlib.Path(__file__).parent
EXP = HERE / "expected"


def main():
    truth, _ = ev.load()
    model = ev.model_records()
    rows = []
    for t in truth:
        for m in ("plain", "layout"):
            rec = r.extract((HERE / f"text_{m}" / f"{t['file']}.txt").read_text(encoding="utf-8"), m)
            routes = {f"rules_{m}": rec, f"model_{m}": model.get((t["file"], m), {})}
            for route, x in routes.items():
                for f in r.FIELDS:
                    rows.append((t["file"], route, f, r.normalise(f, x.get(f)), r.normalise(f, t[f])))
    with open(EXP / "extracted11.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["file", "route", "field", "got", "want"])
        w.writerows(sorted(rows))
    _, _, conf, wrong, parts = rv.confidence()
    with open(EXP / "confidence11.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["file", "agree", "rules_pass", "wrong"])
        for f in sorted(conf):
            w.writerow([f, parts[f][1], parts[f][0], int(wrong[f])])
    print(f"export11: {len(rows)} field rows, {len(conf)} invoices")


if __name__ == "__main__":
    main()

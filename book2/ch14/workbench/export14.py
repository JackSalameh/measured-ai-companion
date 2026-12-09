"""Export the judge's judgements and the gate's per-question scores for the MATLAB check (wb2_14_check.m).
Writes expected/judge14.csv (pair, kind, order, p_a, p_b) and expected/gate14.csv (qid, split, old, new).
Run: python export14.py"""
import csv
import pathlib

import wb2_14_a_judge as ja
import wb2_14_b_gate as gb

HERE = pathlib.Path(__file__).parent


def main():
    pairs, by = ja.load()
    with open(HERE / "expected" / "judge14.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["pair", "kind", "order", "p_a", "p_b"])
        for pid in sorted(by):
            for o in ("xy", "yx"):
                w.writerow([pid, pairs[pid]["kind"], o, by[pid][o]["p_a"], by[pid][o]["p_b"]])
    qs, s = gb.scores()
    with open(HERE / "expected" / "gate14.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["qid", "split", "old", "new"])
        for q in sorted(qs):
            w.writerow([q, qs[q]["split"], s["old"][q], s["new"][q]])
    print(f"export14: {2 * len(by)} judgements, {len(qs)} questions")


if __name__ == "__main__":
    main()
